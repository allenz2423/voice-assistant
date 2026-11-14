"""Small, explicit text-file operations for desktop tasks and readback verification."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path


def _target(path: str) -> Path:
    value = Path(os.path.expandvars(os.path.expanduser(str(path or ""))))
    if not str(path or "").strip():
        raise ValueError("A file path is required.")
    return value.resolve(strict=False)


def read_file(path: str, max_chars: int = 20000) -> str:
    """Read a bounded UTF-8 text file for inspection or independent verification."""
    target = _target(path)
    info = target.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"'{target}' is not a regular file.")
    limit = min(max(int(max_chars), 1), 64000)
    with target.open("rb") as stream:
        data = stream.read(limit + 1)
    content = data[:limit].decode("utf-8", errors="replace")
    truncated = len(data) > limit or info.st_size > limit
    suffix = "\n[truncated]" if truncated else ""
    return f"File: {target}\nBytes: {info.st_size}\nText:\n{content}{suffix}"


def create_file(path: str, content: str) -> str:
    """Create a new UTF-8 text file without ever replacing an existing path."""
    target = _target(path)
    payload = str(content).encode("utf-8")
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        try:
            target.unlink()
        except OSError:
            pass
        raise
    return f"Created {target} ({len(payload)} bytes)."


def write_file(path: str, content: str, overwrite: bool = False) -> str:
    """Create a file, or atomically replace it only when overwrite=True."""
    target = _target(path)
    if not target.exists():
        return create_file(str(target), content)
    if not overwrite:
        raise FileExistsError(f"'{target}' already exists; refusing to overwrite it.")
    if not target.is_file():
        raise ValueError(f"'{target}' is not a regular file.")
    mode = stat.S_IMODE(target.stat().st_mode)
    payload = str(content).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except Exception:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
    return f"Updated {target} ({len(payload)} bytes)."


def edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    """Replace an exact substring in a UTF-8 text file, atomically and preserving its mode."""
    target = _target(path)
    if not target.is_file():
        raise ValueError(f"'{target}' is not a regular file.")
    old = str(old_text)
    if not old:
        raise ValueError("The text to replace must not be empty.")
    try:
        with target.open("r", encoding="utf-8", newline="") as stream:
            content = stream.read()
    except UnicodeDecodeError as exc:
        raise ValueError(f"'{target}' is not a UTF-8 text file.") from exc
    count = content.count(old)
    if count == 0:
        raise ValueError(f"The text to replace was not found in {target}.")
    if count > 1 and not replace_all:
        raise ValueError(
            f"The text to replace appears {count} times in {target}; give more context or set replace_all."
        )
    updated = content.replace(old, str(new_text)) if replace_all else content.replace(old, str(new_text), 1)
    replaced = count if replace_all else 1
    write_file(str(target), updated, overwrite=True)
    return f"Edited {target}: replaced {replaced} occurrence{'s' if replaced != 1 else ''}."


_PROTECTED_ROOTS = tuple(
    Path(p) for p in ("/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/proc", "/sys", "/dev", "/run", "/var")
)


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _refuse_protected(candidate: Path) -> None:
    home = Path.home().resolve(strict=False)
    if candidate == Path("/") or candidate == home or candidate in home.parents:
        raise PermissionError(f"Refusing to delete {candidate}.")
    for root in _PROTECTED_ROOTS:
        if _is_within(candidate, root):
            raise PermissionError(f"Refusing to delete system path {candidate}.")


def _xdg_trash_dir() -> Path:
    data_home = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(data_home) if data_home and os.path.isabs(data_home) else Path.home() / ".local" / "share"
    return base / "Trash"


def _trash_with_xdg(target: Path) -> Path:
    """Move ``target`` into the home trash following the freedesktop.org Trash spec."""
    from datetime import datetime
    from urllib.parse import quote

    trash = _xdg_trash_dir()
    files_dir = trash / "files"
    info_dir = trash / "info"
    files_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    info_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.lstat(target).st_dev != os.stat(files_dir).st_dev:
        raise OSError(
            f"{target} is on a different filesystem from the trash and gio is unavailable; not deleting it."
        )
    stem = target.name
    deletion_date = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    info_text = f"[Trash Info]\nPath={quote(str(target), safe='/')}\nDeletionDate={deletion_date}\n"
    for attempt in range(1, 10000):
        name = stem if attempt == 1 else f"{stem}.{attempt}"
        info_path = info_dir / f"{name}.trashinfo"
        try:
            descriptor = os.open(info_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            continue
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(info_text)
        destination = files_dir / name
        if os.path.lexists(destination):
            info_path.unlink()
            continue
        try:
            os.rename(target, destination)
        except Exception:
            info_path.unlink()
            raise
        return destination
    raise OSError("Could not find a free name in the trash.")


def delete_file(path: str, recursive: bool = False) -> str:
    """Move a file (or, with recursive=True, a directory) to the desktop trash."""
    raw = str(path or "").strip()
    if not raw:
        raise ValueError("A file path is required.")
    expanded = os.path.expandvars(os.path.expanduser(raw))
    lexical = Path(os.path.abspath(expanded))
    # Trash the named entry itself (not a symlink's target), but check both spellings.
    real = lexical.parent.resolve(strict=False) / lexical.name if lexical.name else lexical
    for candidate in {lexical, real}:
        _refuse_protected(candidate)
    if not os.path.lexists(real):
        raise FileNotFoundError(f"'{real}' does not exist.")
    if real.is_dir() and not real.is_symlink() and not recursive:
        raise IsADirectoryError(f"'{real}' is a folder; set recursive to move the whole folder to the trash.")
    trash = _xdg_trash_dir()
    if _is_within(real, trash) or _is_within(trash, real):
        raise PermissionError("Refusing to trash the trash folder itself or anything inside it.")

    gio = shutil.which("gio")
    if gio:
        result = subprocess.run(
            [gio, "trash", "--", str(real)], capture_output=True, text=True, timeout=30, check=False
        )
        if result.returncode == 0:
            return f"Moved {real} to the trash. It can be restored from the trash in the file manager."
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        raise OSError(f"Could not move {real} to the trash: {detail[-1] if detail else 'gio trash failed'}.")
    destination = _trash_with_xdg(real)
    return f"Moved {real} to the trash at {destination}. It can be restored from the trash in the file manager."
