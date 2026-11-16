import asyncio
import os
import signal
import glob
from pathlib import Path
from src.execution.background import spawn

class HardenedJobSupervisor:
    """Spawns jobs in Bubblewrap sandboxes with full GPU access, path bindings, and bwrap parent death-signals."""
    def __init__(self, log_dir="~/.local/state/adam/jobs", workspace="~/workspace", downloads="~/Downloads", max_log_mb: float = 50):
        self.log_dir = Path(log_dir).expanduser()
        self.workspace = Path(workspace).expanduser()
        self.downloads = Path(downloads).expanduser()
        # execution.max_log_mb: cap retained finished-job logs so the jobs
        # directory cannot grow without bound. 0 or below disables pruning.
        self.max_log_bytes = int(float(max_log_mb) * 1024 * 1024) if max_log_mb and max_log_mb > 0 else 0
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.downloads.mkdir(parents=True, exist_ok=True)
        self.active_jobs: dict[str, dict] = {}

    def _get_gpu_device_args(self) -> list[str]:
        args = []
        if os.path.exists("/dev/dri"):
            args.extend(["--dev-bind-try", "/dev/dri", "/dev/dri"])
        for dev_path in glob.glob("/dev/nvidia*"):
            args.extend(["--dev-bind-try", dev_path, dev_path])
        return args

    async def start_sandboxed_job(self, job_id: str, raw_cmd: list[str], arbiter=None) -> int:
        """Launches command inside an isolated Bubblewrap container with GPU access."""
        import re
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", job_id)
        log_dir = self.log_dir.resolve()
        if not str((log_dir / f"{safe_id}.log").resolve()).startswith(str(log_dir)):
            raise ValueError(f"Illegal job_id path traversal: {job_id}")
        # Distinct job_ids (or a repeated one) can sanitize to the same
        # principal, which would make two live jobs share one log file and,
        # worse, let the second start clobber the first's tracked process --
        # orphaning a running job the supervisor could no longer kill, and
        # letting the first job's completion retire the second's entry.
        # Derive one collision-free principal and use it for both the dict
        # key and the log filename.
        counter = 0
        while True:
            key = safe_id if counter == 0 else f"{safe_id}-{counter}"
            log_file = (log_dir / f"{key}.log").resolve()
            if key not in self.active_jobs:
                break
            counter += 1
        # Bound retained finished-job logs before opening a new one.
        self._prune_finished_logs()
        out_fp = await asyncio.to_thread(open, log_file, "wb")

        # Canonical Arch Linux merged-/usr symlinks and isolated PID namespace
        bwrap_cmd = [
            "bwrap",
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib", "/lib64",
            "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/bin", "/sbin",
            "--ro-bind", "/etc", "/etc",
            "--ro-bind", "/sys", "/sys",                            # Needed for NVML / GPU topology
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/dev/shm",                                  # CUDA/POSIX shared memory
            "--tmpfs", "/tmp",
            "--unshare-pid",                                        # bwrap acts as PID 1; auto-reaps all descendants
            "--ro-bind", str(self.downloads), str(self.downloads),  # Access downloads
            "--bind", str(self.workspace), str(self.workspace),      # Output directory
            "--chdir", str(self.workspace),
            "--die-with-parent",                                    # Kills sandbox if Adam exits
        ] + self._get_gpu_device_args() + ["--"] + raw_cmd

        try:
            proc = await asyncio.create_subprocess_exec(
                *bwrap_cmd,
                stdout=out_fp,
                stderr=asyncio.subprocess.STDOUT,
                stdin=asyncio.subprocess.DEVNULL,
                start_new_session=True
            )
        except BaseException:
            # bwrap missing or spawn failure: don't leak the log fd and fd
            # exhaustion over repeated failed starts.
            await asyncio.to_thread(out_fp.close)
            raise

        self.active_jobs[key] = {
            "proc": proc,
            "pgid": proc.pid,
            "out_fp": out_fp,
            "log_file": log_file,
            "label": job_id,
        }

        spawn(self._watch_job(key, job_id, proc, out_fp, arbiter))
        return proc.pid

    def _principal(self, job_id: str) -> str:
        import re
        return re.sub(r"[^a-zA-Z0-9_-]", "_", str(job_id))

    def _prune_finished_logs(self) -> None:
        """Delete oldest finished-job logs until the directory fits max_log_bytes."""
        if self.max_log_bytes <= 0:
            return
        live = {
            str(entry.get("log_file")) for entry in self.active_jobs.values()
            if entry.get("log_file")
        }
        stats = []
        for path in self.log_dir.glob("*.log"):
            try:
                resolved = path.resolve()
                if str(resolved) in live:
                    continue
                stat = resolved.stat()
            except OSError:
                continue
            stats.append((path, stat.st_size, stat.st_mtime))
        total = sum(size for _, size, _ in stats)
        if total <= self.max_log_bytes:
            return
        for path, size, _ in sorted(stats, key=lambda item: item[2]):
            if total <= self.max_log_bytes:
                break
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue
            total -= size

    def _resolve_job(self, job_id: str) -> dict | None:
        """Find a tracked job by the id passed to start_sandboxed_job."""
        for entry in self.active_jobs.values():
            if entry.get("label") == job_id:
                return entry
        job = self.active_jobs.get(job_id)
        if job is not None:
            return job
        principal = self._principal(job_id)
        for key, entry in self.active_jobs.items():
            if key == principal:
                return entry
        return None

    async def kill_job(self, job_id: str):
        """Kills the process group cleanly."""
        job = self._resolve_job(job_id)
        if not job:
            return
        pgid = job["pgid"]
        try:
            os.killpg(pgid, signal.SIGTERM)
            await asyncio.sleep(1.0)
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    async def _watch_job(self, key: str, label: str, proc: asyncio.subprocess.Process, out_fp, arbiter):
        returncode = await proc.wait()
        await asyncio.to_thread(out_fp.close)
        self.active_jobs.pop(key, None)

        status = "succeeded" if returncode == 0 else f"failed with exit code {returncode}"
        print(f"[Supervisor] Background job '{label}' {status}.")
        if arbiter:
            await arbiter.enqueue_notification(
                priority=1,
                message=f"Background job {label} {status}."
            )
