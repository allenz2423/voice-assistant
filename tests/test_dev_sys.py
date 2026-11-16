import subprocess

from src.tools import dev_sys


def _fake_systemctl(monkeypatch, action_rc: int, action_stderr: str = ""):
    """Fake systemctl: is-active always succeeds, the action returns action_rc."""

    def fake_run(argv, **kwargs):
        kind = argv[2] if argv[0] == "systemctl" else argv[0]
        stdout = "active\n" if kind == "is-active" else ""
        stderr = action_stderr if kind in ("restart", "start", "stop") else ""
        rc = 0 if kind == "is-active" else action_rc
        return subprocess.CompletedProcess(argv, returncode=rc, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(dev_sys.shutil, "which", lambda name: "/usr/bin/systemctl")
    monkeypatch.setattr(dev_sys.subprocess, "run", fake_run)


def test_manage_service_reports_failed_user_action(monkeypatch):
    # The user-service branch ignored systemctl's exit code and always said
    # "Executed …". On this host, `systemctl --user restart` of a unit whose
    # is-active succeeds but whose job is refused (e.g. a device unit: rc=3
    # "Job type restart is not applicable", or a masked unit: rc=1) still got a
    # success reply while nothing was restarted.
    _fake_systemctl(
        monkeypatch,
        3,
        "Failed to restart adam-test-unit.service: Job type restart is not applicable for unit adam-test-unit.service.",
    )
    reply = dev_sys.manage_service("restart", "adam-test-unit")
    assert "Could not restart user service 'adam-test-unit'" in reply, reply
    assert "Job type restart is not applicable" in reply, reply
    assert "Executed" not in reply, reply


def test_manage_service_user_action_success_still_reported(monkeypatch):
    _fake_systemctl(monkeypatch, 0)
    reply = dev_sys.manage_service("stop", "adam-test-unit")
    assert reply == "Executed 'stop' on user service 'adam-test-unit'."
