import pytest
import asyncio
from src.tools.weather import get_weather_report
from src.tools.desktop import list_applications, launch_application, manage_clipboard
from src.tools.system_telemetry import get_system_status, list_processes, list_audio_devices, volume_control
from src.tools.media import get_now_playing
from src.tools.web import web_search
from src.tools.timers import TimerManager

@pytest.mark.asyncio
async def test_weather_report():
    report = await get_weather_report("")
    assert isinstance(report, str)
    assert len(report) > 10
    # Should report degrees or error message cleanly
    assert "degrees" in report.lower() or "unable" in report.lower()

@pytest.mark.asyncio
async def test_weather_report_does_not_block_event_loop(monkeypatch):
    import json
    import time
    from src.tools import weather

    payload = json.dumps({
        "current_condition": [{
            "temp_F": "72", "temp_C": "22", "FeelsLikeF": "75", "FeelsLikeC": "24",
            "weatherDesc": [{"value": "Sunny"}], "humidity": "40", "windspeedMiles": "5",
        }],
        "nearest_area": [{"areaName": [{"value": "Oslo"}], "region": [{"value": ""}]}],
        "weather": [{"maxtempF": "80", "mintempF": "60", "maxtempC": "27", "mintempC": "16"}],
    })

    class FakeResponse:
        def read(self):
            return payload.encode("utf-8")
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        time.sleep(0.2)
        return FakeResponse()

    monkeypatch.setattr(weather.urllib.request, "urlopen", fake_urlopen)

    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(heartbeat())
    try:
        report = await weather.get_weather_report("Oslo")
    finally:
        task.cancel()

    assert "Currently in Oslo, it is 72 degrees Fahrenheit (22 Celsius) and sunny." in report
    assert ticks > 0, "event loop was blocked while fetching weather"

def test_list_applications():
    res = list_applications()
    assert isinstance(res, str)
    assert "installed applications" in res.lower()

def test_list_applications_query():
    res = list_applications("alacritty")
    assert isinstance(res, str)
    # Alacritty is installed on this machine
    assert "alacritty" in res.lower() or "installed applications" in res.lower()

def test_get_system_status():
    status = get_system_status()
    assert isinstance(status, str)
    assert "cpu" in status.lower()
    assert "memory" in status.lower() or "gigabytes" in status.lower()

def test_get_system_status_includes_nvidia_gpu_utilization(monkeypatch):
    import subprocess
    from src.tools import system_telemetry

    monkeypatch.setattr(
        system_telemetry.shutil,
        "which",
        lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None,
    )
    monkeypatch.setattr(
        system_telemetry.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout="0, NVIDIA RTX, 42, 7, 1024, 8192\n", stderr=""
        ),
    )

    status = system_telemetry.get_system_status()

    assert "utilization is 7 percent" in status
    assert "temperature is 42 degrees Celsius" in status

def test_get_system_status_does_not_report_rocm_gpu_on_driver_error(monkeypatch):
    import subprocess
    from src.tools import system_telemetry

    monkeypatch.setattr(
        system_telemetry.shutil,
        "which",
        lambda name: "/usr/bin/rocm-smi" if name == "rocm-smi" else None,
    )
    monkeypatch.setattr(
        system_telemetry.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout="", stderr="ERROR: Driver not initialized"
        ),
    )

    status = system_telemetry.get_system_status()

    assert "AMD GPU active" not in status
    assert "GPU telemetry is unavailable" in status

def test_cpu_utilization_uses_idle_and_total_counter_deltas():
    from src.tools.system_telemetry import _cpu_utilization_percent

    assert _cpu_utilization_percent((1000, 600), (1100, 640)) == 60.0
    assert _cpu_utilization_percent((1000, 600), (1000, 600)) is None

def test_list_processes():
    procs = list_processes("cpu", limit=3)
    assert isinstance(procs, str)
    assert "top processes by cpu" in procs.lower()

def test_list_audio_devices():
    devs = list_audio_devices()
    assert isinstance(devs, str)
    assert "audio" in devs.lower()

def test_volume_control():
    from unittest.mock import patch, MagicMock
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="Volume: 50%\n", stderr="")
        res = volume_control("up", 5)
        assert "volume" in res.lower()


def test_audio_and_kill_tools_bound_hung_helpers():
    # volume_control/kill_process run under the shared desktop-action lock
    # (_run_desktop_action). wpctl/pactl block on the audio daemon socket and
    # pkill can stall on wedged procfs: with no timeout a single wedged call
    # parked that lock and starved every other desktop tool. Every call must
    # carry a timeout and a hung helper must return a string, not raise.
    import subprocess as sp
    from unittest.mock import patch
    from src.tools import system_telemetry

    calls = []

    def hung_run(argv, **kwargs):
        calls.append((argv, kwargs))
        raise sp.TimeoutExpired(cmd=argv[0], timeout=kwargs.get("timeout"))

    with patch.object(system_telemetry.shutil, "which", lambda name: f"/usr/bin/{name}"), \
         patch.object(system_telemetry.subprocess, "run", hung_run):
        vol = system_telemetry.volume_control("up", 5)
        assert "did not respond" in vol.lower()
        assert calls[-1][1].get("timeout"), "wpctl call had no timeout"

        kill = system_telemetry.kill_process("SomeApp", force=True)
        assert "still pending" in kill.lower()
        assert calls[-1][1].get("timeout"), "pkill call had no timeout"

        kill_pid = system_telemetry.kill_process("4321")
        assert "still pending" in kill_pid.lower()
        assert calls[-1][1].get("timeout"), "kill call had no timeout"

        devices = system_telemetry.list_audio_devices()
        assert isinstance(devices, str)
        assert all(kwargs.get("timeout") for _, kwargs in calls), "a pactl call had no timeout"


def _volume_env(monkeypatch, manager: str):
    """Patch volume_control onto one backend, recording argv and returning them."""
    from src.tools import system_telemetry

    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)

        class _R:
            returncode = 0
        return _R()

    def fake_which(name):
        return f"/usr/bin/{name}" if name == manager else None

    monkeypatch.setattr(system_telemetry.shutil, "which", fake_which)
    monkeypatch.setattr(system_telemetry.subprocess, "run", fake_run)
    return system_telemetry, calls


def test_volume_control_pactl_honours_schema_actions(monkeypatch):
    # The schema advertises level steps, 'set', and mic mute on every system,
    # but the pactl fallback ignored level (+5% only), omitted 'set' and the
    # mic actions, and answered "Audio volume control is not available" even
    # though pactl was installed and working.
    st, calls = _volume_env(monkeypatch, "pactl")

    res = st.volume_control("up", 20)
    assert "not available" not in res and calls[-1][-1] == "+20%"
    res = st.volume_control("down", 20)
    assert "not available" not in res and calls[-1][-1] == "-20%"
    res = st.volume_control("set", 30)
    assert "not available" not in res and calls[-1] == ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "30%"]
    res = st.volume_control("mute-mic")
    assert "not available" not in res and calls[-1] == ["pactl", "set-source-mute", "@DEFAULT_SOURCE@", "1"]


def test_volume_control_mute_is_deterministic(monkeypatch):
    # 'mute' and 'unmute' were dispatched as 'toggle', so muting an
    # already-muted sink unmuted it and unmuting an unmuted one muted it.
    st, calls = _volume_env(monkeypatch, "wpctl")
    st.volume_control("mute")
    assert calls[-1] == ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1"]
    st.volume_control("unmute")
    assert calls[-1] == ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"]
    st.volume_control("toggle-mute")
    assert calls[-1] == ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "toggle"]
    st.volume_control("mute-mic")
    assert calls[-1] == ["wpctl", "set-mute", "@DEFAULT_AUDIO_SOURCE@", "1"]


def test_kill_process_reports_failed_signals(monkeypatch):
    # kill(1)/pkill(1) exit non-zero when nothing was signalled (missing PID,
    # no name match, EPERM). The old check=False + ignored returncode returned
    # "Sent termination signal ..." for all of them, so Adam told the user the
    # process was terminated when it was still running.
    import subprocess as sp
    from src.tools import system_telemetry

    def fake_run(argv, **kwargs):
        if argv[0] == "kill":
            return sp.CompletedProcess(
                argv, returncode=1,
                stderr="kill: sending signal to 999999 failed: No such process\n",
            )
        return sp.CompletedProcess(argv, returncode=1, stderr="")

    monkeypatch.setattr(system_telemetry.subprocess, "run", fake_run)

    missing_pid = system_telemetry.kill_process("999999")
    assert "Sent termination" not in missing_pid
    assert "999999" in missing_pid and "No such process" in missing_pid

    no_match = system_telemetry.kill_process("definitely-no-such-proc-zzq")
    assert "Sent termination" not in no_match
    assert "definitely-no-such-proc-zzq" in no_match
    assert "no running process" in no_match.lower()


def test_kill_process_reports_real_pids(monkeypatch):
    import subprocess as sp
    from src.tools import system_telemetry

    def fake_run(argv, **kwargs):
        return sp.CompletedProcess(argv, returncode=0, stderr="")

    monkeypatch.setattr(system_telemetry.subprocess, "run", fake_run)
    assert "Sent termination signal" in system_telemetry.kill_process("1234")
    assert "Sent termination signal" in system_telemetry.kill_process("SomeApp", force=True)


@pytest.mark.parametrize(
    "target",
    ["it", "this", "the app", "window", ""],
    ids=["it", "this", "the app", "window", "empty"],
)
def test_kill_process_pronoun_never_broadens_pkill(monkeypatch, target):
    # kill_process's name path runs raw `pkill -f <target>` with no guard.
    # A pronoun or empty target is a machine-wide signal: `pkill -f ""` matches
    # every process (680 on this host) and `pkill -f it` matched 52, including
    # dbus-broker and docker-init. Same closed class as close_application.
    import subprocess as sp
    from src.tools import system_telemetry

    sent = []

    def fake_run(argv, **kwargs):
        sent.append(list(argv))
        return sp.CompletedProcess(argv, returncode=0, stderr="")

    monkeypatch.setattr(system_telemetry.subprocess, "run", fake_run)

    reply = system_telemetry.kill_process(target, force=True)
    broadening = [
        argv for argv in sent
        if argv[0] == "pkill" and any(
            pat.lower() in ("it", "this", "the app", "window", "")
            for pat in argv[argv.index("-f") + 1:]
        )
    ]
    assert not broadening, f"kill_process({target!r}) broadened pkill: {sent}"
    assert "Sent termination signal" not in reply


def test_kill_process_named_target_still_signalls(monkeypatch):
    import subprocess as sp
    from src.tools import system_telemetry

    sent = []

    def fake_run(argv, **kwargs):
        sent.append(list(argv))
        return sp.CompletedProcess(argv, returncode=0, stderr="")

    monkeypatch.setattr(system_telemetry.subprocess, "run", fake_run)

    reply = system_telemetry.kill_process("stuckapp", force=True)
    assert ["pkill", "-9", "-f", "stuckapp"] in sent
    assert "Sent termination signal" in reply and "stuckapp" in reply

def test_now_playing():
    res = get_now_playing()
    assert isinstance(res, str)
    assert len(res) > 0

def test_web_search():
    res = web_search("Linux")
    assert isinstance(res, str)
    assert len(res) > 20
    assert "linux" in res.lower() or "results" in res.lower()

def test_manage_clipboard():
    res = manage_clipboard("read")
    assert isinstance(res, str)
    assert len(res) > 0


def test_manage_clipboard_bound_hung_helpers(monkeypatch):
    # manage_clipboard runs under the shared desktop-action lock
    # (_run_desktop_action, brain.py). A clipboard whose owner died leaves
    # wl-paste/xclip readers blocked forever: every call must carry a timeout
    # and the tool must return a message, never hang or raise.
    import subprocess as sp
    from src.tools import desktop

    calls = []

    def hung_run(argv, **kwargs):
        calls.append((argv, kwargs))
        raise sp.TimeoutExpired(cmd=argv[0], timeout=kwargs.get("timeout"))

    class HungProc:
        communicate_timeouts = []
        def __init__(self, argv, **kwargs):
            calls.append((argv, kwargs))
        def communicate(self, input=None, timeout=None):
            HungProc.communicate_timeouts.append(timeout)
            if timeout is None:
                return ("", "")  # after kill(), the real reaper returns
            raise sp.TimeoutExpired(cmd="clipboard", timeout=timeout)
        def kill(self):
            pass

    monkeypatch.setattr(desktop.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setattr(desktop.subprocess, "run", hung_run)
    monkeypatch.setattr(desktop.subprocess, "Popen", HungProc)

    res = desktop.manage_clipboard("read")
    assert "did not respond" in res
    assert calls and calls[0][0] == ["wl-paste", "--no-newline"]
    assert calls[0][1].get("timeout"), "wl-paste had no timeout"

    calls.clear()
    res = desktop.manage_clipboard("write", "hello")
    assert "did not respond" in res
    assert calls and calls[0][0] == ["wl-copy"]

def test_timer_manager():
    tm = TimerManager()
    res = tm.set_timer(60, "test timer")
    assert "timer set" in res.lower()

    listing = tm.list_timers()
    assert "test timer" in listing.lower()

    cancel = tm.cancel_timer("test timer")
    assert "cancelled" in cancel.lower()

    empty_listing = tm.list_timers()
    assert "no active timers" in empty_listing.lower()

def test_financial_quote():
    from src.tools.financial import get_financial_quote
    res = get_financial_quote("bitcoin")
    assert isinstance(res, str)
    assert "bitcoin" in res.lower() or "unable" in res.lower()

def test_calculate_math():
    from src.tools.math_calc import calculate_math
    assert "144" in calculate_math("12 * 12")
    assert "4" in calculate_math("sqrt(16)")
    assert "15" in calculate_math("10% of 150")


@pytest.mark.parametrize(
    "expression",
    [
        "2.5.4 miles to km",
        "1..2 c to f",
        "99.9.9 f to c",
        "7.7.7 km to miles",
        "3.3.3 gb to mb",
        "2.5.4 % of 300",
    ],
    ids=["miles", "c2f", "f2c", "km2mi", "gb2mb", "percent"],
)
def test_calculate_math_unit_branches_never_raise_on_multi_dot_numbers(expression):
    # The unit-conversion regexes accept multiple dots ([0-9.]+), then call
    # float() OUTSIDE any try block: "2.5.4 miles to km" escapes calculate_math
    # as ValueError instead of returning the tool's usual error string.
    from src.tools.math_calc import calculate_math

    result = calculate_math(expression)
    assert isinstance(result, str)
    assert "Could not evaluate" in result or "equal" not in result


def test_calculate_math_handles_percent_of_phrasing():
    # The tool schema advertises '15% of 250' as a valid expression; the AST
    # path used to reject it outright (bare '%' is modulo, 'of' has no operand).
    from src.tools.math_calc import calculate_math

    result = calculate_math("15% of 250")
    assert "Could not evaluate" not in result
    assert "37.5" in result
    assert "15" in calculate_math("15 percent of 100")

def test_calculate_math_keeps_hex_literals_despite_x_rewrite():
    # The spoken-multiplication rewrite ("2x + 3" -> "2* + 3") must not corrupt
    # hex literals: 0x10 used to silently become 0*10 and answer 1.
    from src.tools.math_calc import calculate_math

    assert "17" in calculate_math("0x10 + 1")
    assert "255" in calculate_math("0xFF")
    assert "6" in calculate_math("2x + 3")


def test_calculate_math_rejects_exponent_bombs():
    import subprocess
    import sys
    from pathlib import Path

    from src.tools.math_calc import calculate_math

    assert "64" in calculate_math("2**6")
    assert "The result of 10**500" in calculate_math("10**500")

    # A bomb like 9**9**9**9 must be refused quickly instead of grinding
    # forever in the tool worker thread; run it isolated so a regression
    # cannot hang the whole test session.
    code = (
        "from src.tools.math_calc import calculate_math; "
        "print(calculate_math('9**9**9**9'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0
    assert "could not evaluate" in result.stdout.lower()

def test_check_system_updates():
    from src.tools.dev_sys import check_system_updates
    res = check_system_updates()
    assert isinstance(res, str)
    assert len(res) > 5

def test_manage_service():
    from src.tools.dev_sys import manage_service
    res = manage_service("status", "adam")
    assert isinstance(res, str)
    assert "service" in res.lower() or "adam" in res.lower()


def test_manage_service_survives_hung_systemctl(monkeypatch):
    # systemctl start/stop/restart block until the unit job finishes; a wedged
    # ExecStop must not park the tool worker forever with no timeout.
    import subprocess as sp

    from src.tools.dev_sys import manage_service

    calls: list[tuple] = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        if argv[2] == "is-active":
            return sp.CompletedProcess(argv, 3, "inactive\n", "")
        raise sp.TimeoutExpired(argv, kwargs.get("timeout"))

    monkeypatch.setattr("src.tools.dev_sys.subprocess.run", fake_run)
    monkeypatch.setattr("src.tools.dev_sys.shutil.which", lambda name: "/usr/bin/systemctl")

    res = manage_service("restart", "adam")
    assert isinstance(res, str) and "restart" in res
    # Every systemctl call in the path must carry a timeout.
    assert calls and all(kwargs.get("timeout") is not None for _, kwargs in calls)

def test_git_repo_status():
    from src.tools.dev_sys import git_repo_status
    res = git_repo_status()
    assert isinstance(res, str)
    assert "branch" in res.lower() or "repository" in res.lower()

def test_docker_container_status():
    from src.tools.dev_sys import docker_container_status
    res = docker_container_status()
    assert isinstance(res, str)
    assert len(res) > 5

def test_get_open_windows_prompt_context(monkeypatch):
    from types import SimpleNamespace
    from src.tools import desktop

    context = "Desktop State:\nWorkspace: 2 | Focused Window: Browser"
    environment_refreshes = []
    backend = SimpleNamespace(get_open_windows_prompt_context=lambda: context)
    monkeypatch.setattr(desktop, "ensure_gui_environment", lambda: environment_refreshes.append(True))
    monkeypatch.setattr(desktop, "get_active_backend", lambda: backend)

    state = desktop.get_open_windows_prompt_context()

    assert isinstance(state, str)
    assert state == context
    assert environment_refreshes == [True]

def test_resolve_application_entry_aliases():
    from src.tools.desktop import _resolve_application_entry, _scan_desktop_entries
    apps = _scan_desktop_entries()
    
    # Test discord alias -> vesktop
    discord_app = _resolve_application_entry("discord", apps)
    if discord_app:
        assert "vesktop" in discord_app["exec"].lower() or "discord" in discord_app["exec"].lower()

    # Test obs alias -> obs
    obs_app = _resolve_application_entry("obs", apps)
    if obs_app:
        assert "obs" in obs_app["exec"].lower()

    # Test edge alias -> edge
    edge_app = _resolve_application_entry("edge", apps)
    if edge_app:
        assert "edge" in edge_app["exec"].lower()

def test_close_application_active_pronoun():
    from unittest.mock import patch, MagicMock
    from src.tools.desktop import close_application
    # Empty or pronoun should target active without error and without touching real desktop windows
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0, stdout="ok\n", stderr="")
        res = close_application("it")
        assert isinstance(res, str)
        assert len(res) > 0
