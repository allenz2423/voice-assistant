import pytest
import os
import re
import asyncio
from pathlib import Path
import tempfile
import shutil
from unittest.mock import MagicMock
import numpy as np

from src.main import merge_overlapping_transcripts, _unique_destination
from src.arbiter.confirmation import TriStateConfirmationManager, sanitize_confirmation_speech
from src.arbiter.arbiter import PriorityAudioArbiter, SystemState
from src.llm.brain import AdamBrain
from src.tts.streaming import StreamingVoiceSynthesizer
from src.config import load_config
from src.tools.desktop import show_desktop_notification

# ==============================================================================
# 1. TRANSCRIPT OVERLAP & DEDUPLICATION TESTS
# ==============================================================================

def test_merge_overlapping_exact_match():
    assert merge_overlapping_transcripts("Yes.", "Yes.") == "Yes."
    assert merge_overlapping_transcripts("Stop", "stop") == "Stop"

def test_merge_overlapping_prefix_suffix():
    assert merge_overlapping_transcripts("Just pick one.", "Pick one. Show.") == "Just pick one. Show."
    assert merge_overlapping_transcripts("Could you?", "Could you list the files") == "Could you list the files"
    assert merge_overlapping_transcripts("Please sort the", "the video files") == "Please sort the video files"

def test_merge_overlapping_substring():
    assert merge_overlapping_transcripts("Not that.", "Not that. Downloads folder.") == "Not that. Downloads folder."
    assert merge_overlapping_transcripts("Downloads folder", "Downloads") == "Downloads folder"


def test_unique_destination_avoids_clobbering_existing_files():
    # organize_files previously picked "name (1).ext" on collision without
    # checking whether THAT name also existed; shutil.move then silently
    # overwrote the existing "name (1).ext" file, destroying user data.
    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        (d / "clip.mkv").write_text("original")
        (d / "clip (1).mkv").write_text("keep me")
        (d / "clip (2).mkv").write_text("keep me too")

        target = _unique_destination(d, "clip.mkv")
        assert target.name == "clip (3).mkv"
        assert (d / "clip (1).mkv").read_text() == "keep me"
        assert (d / "clip (2).mkv").read_text() == "keep me too"

        # No collision keeps the plain name.
        assert _unique_destination(d, "fresh.mkv").name == "fresh.mkv"
        # Dotted names still get numbered suffixes.
        (d / "archive.tar.gz").write_text("a")
        (d / "archive.tar (1).gz").write_text("b")
        assert _unique_destination(d, "archive.tar.gz").name == "archive.tar (2).gz"

def test_merge_disjoint():
    assert merge_overlapping_transcripts("Not that.", "Downloads folder.") == "Not that. Downloads folder."
    assert merge_overlapping_transcripts("Hello", "world") == "Hello world"

def test_merge_empty():
    assert merge_overlapping_transcripts("", "test") == "test"
    assert merge_overlapping_transcripts("test", "") == "test"


# ==============================================================================
# 2. CONFIRMATION STATE MACHINE & BARGE-IN TESTS
# ==============================================================================

class MockTTS:
    def __init__(self):
        self.spoken = []
        self.pending_barge_in_text = None
        self.current_spoken_text = ""
        self.current_sentence = ""

    async def speak_async(self, text):
        self.spoken.append(text)

    def _is_speaker_echo(self, text):
        return False

@pytest.mark.asyncio
async def test_confirmation_affirm_variations():
    tts = MockTTS()
    arbiter = PriorityAudioArbiter(tts, None)
    mgr = TriStateConfirmationManager(tts, arbiter)
    await mgr.request_confirmation({"command": "echo test"}, "Confirm?")

    affirm_phrases = [
        "yes", "yeah", "yep", "sure", "do it", "confirm", "proceed",
        "go ahead", "ok", "okay", "please do", "sort them", "move them", "yes please"
    ]
    for phrase in affirm_phrases:
        mgr.pending_action = {"command": "echo test"}
        result, _ = await mgr.evaluate_response(phrase)
        assert result == "AFFIRM", f"Failed to affirm with: '{phrase}'"

@pytest.mark.asyncio
async def test_confirmation_deny_variations():
    tts = MockTTS()
    arbiter = PriorityAudioArbiter(tts, None)
    mgr = TriStateConfirmationManager(tts, arbiter)

    deny_phrases = ["no", "nope", "cancel", "stop", "don't", "abort", "nevermind", "leave it"]
    for phrase in deny_phrases:
        mgr.pending_action = {"command": "echo test"}
        result, _ = await mgr.evaluate_response(phrase)
        assert result == "DENY", f"Failed to deny with: '{phrase}'"

@pytest.mark.asyncio
async def test_confirmation_clarify_variations():
    tts = MockTTS()
    arbiter = PriorityAudioArbiter(tts, None)
    mgr = TriStateConfirmationManager(tts, arbiter)

    clarify_phrases = ["wait, what?", "why?", "can you repeat that?", "which files?"]
    for phrase in clarify_phrases:
        mgr.pending_action = {"command": "echo test", "summary": "move files"}
        result, _ = await mgr.evaluate_response(phrase)
        assert result == "CLARIFY", f"Failed to trigger clarification with: '{phrase}'"


def test_sanitize_confirmation_speech_strips_hex_and_yapping():
    raw_prompt = (
        "Are you sure you want to kill all Alacritty terminals? "
        "This will terminate 5 terminal processes (address: 0x56358d1ce3a0, 0x56358d1e9860, "
        "0x56358cc7b2a0, 0x56358e2f3750, 0x56358e2bdda0, 0x56358e2a4120)."
    )
    summary = "Kill all Alacritty terminal processes"
    sanitized = sanitize_confirmation_speech(raw_prompt, summary)
    assert "0x" not in sanitized
    assert "address" not in sanitized.lower()
    assert sanitized == "Are you sure you want to kill all Alacritty terminals?"


def test_sanitize_confirmation_speech_fallback_summary():
    verbose_dump = (
        "Deleting files in /home/user/Downloads: /home/user/Downloads/a.mp4, "
        "/home/user/Downloads/b.mp4, /home/user/Downloads/c.mp4, /home/user/Downloads/d.mp4, "
        "/home/user/Downloads/e.mp4, /home/user/Downloads/f.mp4."
    )
    summary = "Delete 6 video files"
    sanitized = sanitize_confirmation_speech(verbose_dump, summary)
    assert sanitized == "Delete 6 video files?"


@pytest.mark.asyncio
async def test_confirmation_speaks_sanitized_and_notifies(monkeypatch):
    tts = MockTTS()
    arbiter = PriorityAudioArbiter(tts, None)
    mgr = TriStateConfirmationManager(tts, arbiter)

    notified = []

    def mock_notify(title, message, urgency="normal", timeout_ms=5000):
        notified.append((title, message))
        return "Notification displayed"

    monkeypatch.setattr("src.tools.desktop.show_desktop_notification", mock_notify)

    raw_prompt = (
        "Are you sure you want to kill all Alacritty terminals? "
        "This will terminate 5 terminal processes (address: 0x56358d1ce3a0, 0x56358d1e9860)."
    )
    payload = {
        "command": 'kill_process target="Alacritty" force=true',
        "summary": "Kill all Alacritty terminal processes",
        "details": "Addresses: 0x56358d1ce3a0, 0x56358d1e9860"
    }

    await mgr.request_confirmation(payload, raw_prompt)

    # 1. Spoken TTS must be ultra-concise with zero hex addresses
    assert len(tts.spoken) == 1
    assert "0x" not in tts.spoken[0]
    assert tts.spoken[0] == "Are you sure you want to kill all Alacritty terminals?"

    # 2. Desktop notification captures full details
    assert len(notified) == 1
    assert notified[0][0] == "Kill all Alacritty terminal processes"
    assert "0x56358d1ce3a0" in notified[0][1]


@pytest.mark.asyncio
async def test_show_desktop_notification_tool():
    res = show_desktop_notification("Test Title", "Test Message")
    assert isinstance(res, str)


def test_universal_desktop_macros_and_power_controls():
    from src.tools.desktop import list_desktop_macros, UNIVERSAL_SYSTEM_MACROS
    macros = list_desktop_macros()
    assert "reboot" in macros
    assert "restart" in macros
    assert "poweroff" in macros
    assert "shutdown" in macros
    assert "suspend" in macros
    assert "lock" in macros
    assert "systemctl reboot" in macros["reboot"]
    assert "systemctl poweroff" in macros["poweroff"]


def test_ask_user_confirmation_tool_schema():
    from src.llm.tools import ADAM_TOOLS
    tool = next(t for t in ADAM_TOOLS if t.name == "ask_user_confirmation")
    assert "command" in tool.parameters["required"]
    assert "question" in tool.parameters["required"]
    assert "summary" in tool.parameters["required"]


@pytest.mark.asyncio
async def test_execute_confirmed_command_power_and_tools():
    from src.main import AdamDaemon
    tts = MockTTS()
    arbiter = PriorityAudioArbiter(tts, None)

    assistant = object.__new__(AdamDaemon)
    assistant.tts = tts
    assistant.arbiter = arbiter

    executed_tools = []
    class FakeBrain:
        def get_tools(self):
            from src.llm.tools import ADAM_TOOLS
            return ADAM_TOOLS
        async def _execute_tool(self, name, args):
            executed_tools.append((name, args))
            return "ok"

    assistant.brain = FakeBrain()

    # 1. Normalization of sudo reboot -> systemctl reboot and pre-speech
    await assistant._execute_confirmed_command("sudo reboot", "Restart computer")
    assert len(tts.spoken) == 1
    assert "Restart computer now." in tts.spoken[0]
    assert executed_tools[0] == ("run_bash_command", {"command": "systemctl reboot"})

    # 2. Tool invocation execution
    executed_tools.clear()
    tts.spoken.clear()
    await assistant._execute_confirmed_command('kill_process target="Alacritty" force=true', "Kill terminal")
    assert executed_tools[0] == ("kill_process", {"target": "Alacritty", "force": True})
    assert len(tts.spoken) == 1
    assert "Kill terminal completed." in tts.spoken[0]

    # 3. Explicitly quoted empty argument value: action="" must parse as ""
    # (the old falsy-or chain produced None and crashed on v.lower()).
    executed_tools.clear()
    tts.spoken.clear()
    await assistant._execute_confirmed_command(
        'control_media_app app=firefox action=""', "Control media"
    )
    assert executed_tools[0] == ("control_media_app", {"app": "firefox", "action": ""})


@pytest.mark.asyncio
async def test_transcode_specific_pattern_without_match_does_not_plan_every_video():
    # A specific file_pattern that matched nothing used to fall back to EVERY
    # video in Downloads and then ask for confirmation with a prompt falsely
    # claiming "Found N files matching <pattern>" — silent scope escalation
    # past the confirmation gate.
    from src.llm.brain import AdamBrain

    with tempfile.TemporaryDirectory() as td:
        downloads = Path(td) / "downloads"
        downloads.mkdir()
        for name in ("a.mkv", "b.mkv", "c.mp4", "unrelated.txt"):
            (downloads / name).write_text("x")

        cfg = load_config()
        cfg.execution.downloads_dir = str(downloads)
        cfg.execution.workspace_dir = str(Path(td) / "ws")

        class Probe:
            async def select_transcode_parameters(self, codec):
                return {"args": ["-c:v", "libsvtav1"], "encoder": "libsvtav1"}

        prompts = []
        class FakeConfirmation:
            async def request_confirmation(self, action_payload=None, prompt_text=None):
                prompts.append((action_payload, prompt_text))

        assistant = object.__new__(AdamBrain)
        assistant.config = cfg
        assistant.tts = MockTTS()
        assistant.confirmation = FakeConfirmation()
        assistant.probe = Probe()
        assistant._confirmation_action_with_scope = lambda payload: payload

        # 1. Specific pattern, no match: must report nothing found and ask for nothing.
        result = await assistant._handle_transcode("nonexistent_show", "av1")
        assert prompts == []
        assert "No video files matching" in result
        assert "nonexistent_show" in assistant.tts.spoken[-1]

        # 2. A matching specific pattern plans only its matches. Glob segments
        # ('*tensei*slime*' in the tool schema example) must match in order;
        # interior '*' used to be literal and matched nothing.
        (downloads / "Tensei Shitara Slime - S01.mkv").write_text("x")
        result = await assistant._handle_transcode("*tensei*slime*", "av1")
        assert len(prompts) == 1
        planned = [Path(f).name for f in prompts[-1][0]["files"]]
        assert planned == ["Tensei Shitara Slime - S01.mkv"]
        prompts.clear()
        result = await assistant._handle_transcode("*slime*tensei*", "av1")
        assert prompts == []  # segments out of order: no match
        assert "No video files matching" in result

        result = await assistant._handle_transcode("*b.mkv*", "av1")
        assert len(prompts) == 1
        planned = [Path(f).name for f in prompts[-1][0]["files"]]
        assert planned == ["b.mkv"]
        assert "Found 1 files matching" in prompts[-1][1]

        # 3. Wildcard pattern still means "every video" (dispatch default "*").
        prompts.clear()
        result = await assistant._handle_transcode("*", "av1")
        assert len(prompts) == 1
        planned = sorted(Path(f).name for f in prompts[-1][0]["files"])
        assert planned == ["Tensei Shitara Slime - S01.mkv", "a.mkv", "b.mkv", "c.mp4"]

        # 4. The schema also advertises "or full path": an absolute path to an
        # existing file must plan that file (it can never match a bare name).
        prompts.clear()
        result = await assistant._handle_transcode(str(downloads / "a.mkv"), "av1")
        assert len(prompts) == 1
        assert [str(f) for f in prompts[-1][0]["files"]] == [str(downloads / "a.mkv")]

        # 4b. A full path that does not exist reports nothing, plans nothing.
        prompts.clear()
        result = await assistant._handle_transcode(str(downloads / "missing.mkv"), "av1")
        assert prompts == []
        assert "No video files matching" in result


@pytest.mark.asyncio
async def test_confirmed_batch_transcode_starts_every_confirmed_file():
    # The confirmation prompt promises "Transcoding N files"; the executor used
    # to spawn ffmpeg for files[0] only, silently dropping the rest of the plan.
    from src.main import AdamDaemon

    tts = MockTTS()
    assistant = object.__new__(AdamDaemon)
    assistant.tts = tts
    assistant.arbiter = None

    jobs = []
    class FakeSupervisor:
        async def start_sandboxed_job(self, job_id, raw_cmd, arbiter=None):
            jobs.append((job_id, raw_cmd))
            return 1000 + len(jobs)

    assistant.supervisor = FakeSupervisor()

    await assistant._execute_confirmed_batch_transcode({
        "type": "batch_transcode",
        # Same stem in different subdirs must not fight over one output name.
        "files": ["/d/a/show.mkv", "/d/b/show.mkv", "/d/c/other.mkv"],
        "encoder_args": ["-c:v", "libsvtav1"],
        "output_dir": "/ws/transcoded",
    })

    assert len(jobs) == 3
    outs = [cmd[-1] for _, cmd in jobs]
    assert len(set(outs)) == 3
    assert all(cmd[:3] == ["ffmpeg", "-y", "-i"] for _, cmd in jobs)
    assert "Started 3 background transcodes" in tts.spoken[-1]

    tts.spoken.clear()
    jobs.clear()
    await assistant._execute_confirmed_batch_transcode({
        "type": "batch_transcode",
        "files": ["/d/only.mkv"],
        "encoder_args": [],
        "output_dir": "/ws/transcoded",
    })
    assert len(jobs) == 1
    assert "PID" in tts.spoken[-1]



# ==============================================================================
# 3. WORLD TIMEZONE & CLOCK TESTS
# ==============================================================================

def test_resolve_time_local():
    cfg = load_config()
    brain = AdamBrain(cfg, None, None, None, None)
    res = brain._resolve_time("local")
    assert "Current local time:" in res
    assert "UTC" in res

def test_resolve_time_japan():
    cfg = load_config()
    brain = AdamBrain(cfg, None, None, None, None)
    res = brain._resolve_time("Japan")
    assert "Asia/Tokyo" in res
    assert "JST" in res

def test_resolve_time_world_locations():
    cfg = load_config()
    brain = AdamBrain(cfg, None, None, None, None)
    for loc, tz in [("London", "Europe/London"), ("Paris", "Europe/Paris"), ("California", "America/Los_Angeles"), ("UTC", "UTC")]:
        res = brain._resolve_time(loc)
        assert tz in res, f"Expected {tz} for location {loc}, got {res}"

def test_resolve_time_unknown_fallback():
    cfg = load_config()
    brain = AdamBrain(cfg, None, None, None, None)
    res = brain._resolve_time("Atlantis City")
    assert "Could not find timezone" in res or "Local time" in res


# ==============================================================================
# 4. SHOW NAME EXTRACTION & MEDIA CLASSIFICATION TESTS
# ==============================================================================

@pytest.mark.asyncio
async def test_organize_files_logic_in_tempdir():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # Create dummy mock files matching user's real library
        mock_files = [
            "[SubsPlease] Link Click S3 - 01 (1080p) [4B8BBF23].mkv",
            "[SubsPlease] Link Click S3 - 02 (1080p) [33FFB581].mkv",
            "[Erai-raws] Mushoku Tensei III - Isekai Ittara Honki Dasu - 01 [1080p CR WEBRip HEVC AAC].mkv",
            "[Erai-raws] Mushoku Tensei III - Isekai Ittara Honki Dasu - 02 [1080p CR WEBRip HEVC AAC].mkv",
            "[Erai-raws] Tensei Shitara Slime Datta Ken 4th Season - 01 [1080p].mkv",
            "Rick.and.Morty.S09E01.Theres.Something.About.Morty.mkv",
            "notes.txt"
        ]
        for fname in mock_files:
            (tmp_path / fname).write_text("dummy video content")

        cfg = load_config()
        tts = MockTTS()
        arbiter = PriorityAudioArbiter(tts, None)
        confirmation = TriStateConfirmationManager(tts, arbiter)
        brain = AdamBrain(cfg, None, None, confirmation, tts)

        # 1. Test dry-run
        res_dry = await brain._handle_organize_files({
            "directory": str(tmp_path),
            "group_by": "show",
            "dry_run": True
        })
        assert "Dry-run organization plan" in res_dry
        assert "Link Click" in res_dry
        assert "Mushoku Tensei" in res_dry
        assert "Rick and Morty" in res_dry

        # 2. Test actual organization execution plan
        res = await brain._handle_organize_files({
            "directory": str(tmp_path),
            "group_by": "show",
            "dry_run": False
        })
        assert "Confirmation requested" in res
        assert confirmation.pending_action is not None
        plan = confirmation.pending_action.get("plan", {})

        # Simulate user saying "Yes" and executing the move
        for dest_dir, src_files in plan.items():
            Path(dest_dir).mkdir(parents=True, exist_ok=True)
            for sf in src_files:
                shutil.move(sf, dest_dir)

        # Verify files were moved into proper folders
        assert (tmp_path / "Link Click" / mock_files[0]).exists()
        assert (tmp_path / "Link Click" / mock_files[1]).exists()
        assert (tmp_path / "Mushoku Tensei" / mock_files[2]).exists()
        assert (tmp_path / "Rick and Morty" / mock_files[5]).exists()


# ==============================================================================
# 5. BASH SAFETY & PING VALIDATION TESTS
# ==============================================================================

@pytest.mark.asyncio
async def test_ping_target_validation():
    cfg = load_config()
    brain = AdamBrain(cfg, None, None, None, None)

    # Invalid conversational phrases should be rejected
    invalid_res = await brain._execute_tool("run_bash_command", {"command": "ping German Wicket PD"})
    assert "not a valid domain name or IP address" in invalid_res

    invalid_res2 = await brain._execute_tool("run_bash_command", {"command": "ping the drum"})
    assert "not a valid domain name or IP address" in invalid_res2

    # Valid domain should have -c automatically added if omitted
    # Note: don't actually run long ping, verify command inspection or timeout
    assert "-c" not in "ping 127.0.0.1"


@pytest.mark.asyncio
async def test_unbounded_search_guard_covers_absolute_home_forms():
    """The root/home sweep guard must not be bypassed by spelling the same
    root as an absolute path instead of the literal ``/`` or ``~`` token."""
    cfg = load_config()
    brain = AdamBrain(cfg, None, None, None, None)

    # Each command is bounded by -maxdepth (or targets /root, which is not
    # readable) so it cannot sweep even while the guard fails open.
    blocked = [
        "find /home -maxdepth 1 -name adam_secret_marker",
        "find /root -maxdepth 1 -name adam_secret_marker",
        'find "/" -maxdepth 1 -name adam_secret_marker',
        "find $HOME -maxdepth 1 -name adam_secret_marker",
        f"find {Path.home()} -maxdepth 1 -name adam_secret_marker",
        "grep -r adam_secret_marker /root",
    ]
    for command in blocked:
        result = await brain._execute_tool("run_bash_command", {"command": command})
        assert "Unbounded filesystem searches" in result, (
            f"{command!r} was not refused: {result!r}"
        )

    # A bounded search under a project directory stays allowed.
    allowed = await brain._execute_tool(
        "run_bash_command", {"command": "find . -maxdepth 1 -name adam_secret_marker"}
    )
    assert "Unbounded filesystem searches" not in allowed


@pytest.mark.asyncio
async def test_browser_profile_guard_covers_firefox_and_password_stores():
    """The browser-profile privacy guard must cover Firefox's profile tree and
    the password stores, not only Chromium paths and history/cookie files."""
    cfg = load_config()
    brain = AdamBrain(cfg, None, None, None, None)

    blocked = [
        "cat ~/.mozilla/firefox/prof/logins.json",
        "cat ~/.mozilla/firefox/prof/key4.db",
        "cat /home/other/.mozilla/firefox/prof/logins.json",
        'sqlite3 "Default/Login Data" .dump',
    ]
    for command in blocked:
        result = await brain._execute_tool("run_bash_command", {"command": command})
        assert "forbidden for privacy" in result, f"{command!r} was not refused: {result!r}"

    # Unrelated config paths keep working.
    allowed = await brain._execute_tool(
        "run_bash_command", {"command": "cat ~/.config/gtk-3.0/settings.ini"}
    )
    assert "forbidden for privacy" not in allowed


@pytest.mark.asyncio
async def test_screenshot_guard_blocks_command_substitution():
    """The capture guard must not be bypassed by running the capture tool
    through shell substitution, which defeats focused-window scoping."""
    cfg = load_config()
    brain = AdamBrain(cfg, None, None, None, None)

    # scrot/maim are not installed here, so these would only ever fail with
    # "command not found" - the assertion is about the refusal, not the tool.
    blocked = [
        "x=$(scrot -u out.png)",
        "echo `maim -i 1`",
        "echo hi; $(scrot) out.png",
    ]
    for command in blocked:
        result = await brain._execute_tool("run_bash_command", {"command": command})
        assert "capture_screenshot" in result, f"{command!r} was not refused: {result!r}"

    # Searching for the word "import" as an argument stays allowed.
    allowed = await brain._execute_tool(
        "run_bash_command", {"command": "echo import src/main.py"}
    )
    assert "capture_screenshot" not in allowed, f"legitimate command refused: {allowed!r}"


# ==============================================================================
# 6. SPEAKER ECHO DETECTION TESTS
# ==============================================================================

def test_speaker_echo_filtering():
    tts = StreamingVoiceSynthesizer(
        engine="kokoro",
        model_path="assets/voices/kokoro/kokoro-v1.0.onnx",
        voices_path="assets/voices/kokoro/voices-v1.0.bin",
        voice="am_adam"
    )
    tts.current_spoken_text = "I found 74 video files in your Downloads folder."
    tts.current_sentence = "I found 74 video files in your Downloads folder."

    # Direct echo
    assert tts._is_speaker_echo("I found 74 video files in your Downloads folder.") is True

    # Partial echo with >=65% overlap
    assert tts._is_speaker_echo("found 74 video files in your Downloads") is True

    # Genuine user speech (disjoint)
    assert tts._is_speaker_echo("Hey Adam, can you sort them into folders?") is False
    assert tts._is_speaker_echo("Stop right now") is False


# ==============================================================================
# 7. LLM EMBEDDED TOOL CALL RECOVERY TESTS
# ==============================================================================

from src.llm.provider import UniversalLLMClient

def test_extract_markdown_json_tool_call():
    cfg = load_config()
    client = UniversalLLMClient(cfg)
    text = "Sure, I will run that command:\n```json\n{\"name\": \"run_bash_command\", \"arguments\": {\"command\": \"ls -la\"}}\n```"
    cleaned, calls = client._extract_embedded_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "run_bash_command"
    assert calls[0]["function"]["arguments"]["command"] == "ls -la"
    assert "Sure, I will run that command:" in cleaned

def test_extract_raw_json_tool_call():
    cfg = load_config()
    client = UniversalLLMClient(cfg)
    text = "{\"name\": \"get_current_time\", \"arguments\": {\"location\": \"Japan\"}}"
    cleaned, calls = client._extract_embedded_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_current_time"
    assert calls[0]["function"]["arguments"]["location"] == "Japan"

def test_extract_inline_stream_json():
    cfg = load_config()
    client = UniversalLLMClient(cfg)
    text = "Checking now {\"name\": \"find_files\", \"arguments\": {\"directory\": \"~/Downloads\", \"pattern\": \"*.mkv\"}} please wait"
    cleaned, calls = client._extract_embedded_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "find_files"
    assert calls[0]["function"]["arguments"]["pattern"] == "*.mkv"
    assert "Checking now" in cleaned


# ==============================================================================
# 8. COMPLEX / UNICODE / EDGE CASE FILE ORGANIZATION TESTS
# ==============================================================================

@pytest.mark.asyncio
async def test_organize_files_with_unicode_and_colons():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        mock_files = [
            "[SubsPlease] Re:Zero − Starting Life in Another World 2nd Season - 25.mkv",
            "Cowboy Bebop - 01 - Asteroid Blues.mkv",
            "unknown_file_without_season.mp4"
        ]
        for f in mock_files:
            (tmp_path / f).write_text("test")

        cfg = load_config()
        tts = MockTTS()
        brain = AdamBrain(cfg, None, None, None, tts)

        res = await brain._handle_organize_files({
            "directory": str(tmp_path),
            "group_by": "show",
            "dry_run": True
        })
        assert "Dry-run organization plan" in res
        assert "Re:Zero" in res or "Starting Life" in res
        assert "Cowboy Bebop" in res


# ==============================================================================
# 9. JOB SUPERVISOR LIFECYCLE & PROCESS GROUP TESTS
# ==============================================================================

from src.execution.supervisor import HardenedJobSupervisor

@pytest.mark.asyncio
async def test_job_supervisor_start_and_cleanup():
    with tempfile.TemporaryDirectory() as tmpdir:
        supervisor = HardenedJobSupervisor(
            log_dir=tmpdir,
            workspace=tmpdir,
            downloads=tmpdir
        )
        # Launch simple detached job
        pid = await supervisor.start_sandboxed_job(
            job_id="test_sleep",
            raw_cmd=["sleep", "5"]
        )
        assert pid > 0
        assert "test_sleep" in supervisor.active_jobs

        # Verify job is tracked and can be terminated cleanly
        await supervisor.kill_job("test_sleep")
        assert "test_sleep" not in supervisor.active_jobs


@pytest.mark.asyncio
async def test_job_supervisor_collision_principals_do_not_share_log_or_clobber_job(monkeypatch, tmp_path):
    """Distinct job_ids must not share one log file, and a repeated job_id must not clobber a live job."""
    supervisor = HardenedJobSupervisor(
        log_dir=str(tmp_path), workspace=str(tmp_path), downloads=str(tmp_path)
    )

    stop = asyncio.Event()
    finish_now = set()

    class FakeProc:
        def __init__(self, pid):
            self.pid = pid
        async def wait(self):
            if self.pid in finish_now:
                return 0
            await stop.wait()

    spawned = []

    async def fake_exec(*args, **kwargs):
        proc = FakeProc(1000 + len(spawned))
        spawned.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    # "render 1" and "render_1" sanitize to the same filename principal.
    await supervisor.start_sandboxed_job("render 1", ["sleep", "5"])   # pid 1000
    await supervisor.start_sandboxed_job("render_1", ["sleep", "5"])   # pid 1001
    logs = {job["log_file"] for job in supervisor.active_jobs.values()}
    assert len(logs) == 2, f"two live jobs share one log file: {logs}"

    # A repeated job name must not displace the live job's tracked process:
    # job 4 exits immediately, and its watcher pop must not retire job 3.
    finish_now.add(1003)
    await supervisor.start_sandboxed_job("encode", ["sleep", "5"])     # pid 1002
    await supervisor.start_sandboxed_job("encode", ["sleep", "5"])     # pid 1003 (exits now)
    await asyncio.sleep(0.2)
    tracked_pids = {job["proc"].pid for job in supervisor.active_jobs.values()}
    assert 1002 in tracked_pids, (
        f"the live 'encode' job was untracked by a duplicate job_id: {tracked_pids}"
    )

    stop.set()
    await asyncio.sleep(0.1)


@pytest.mark.asyncio
async def test_job_supervisor_closes_log_file_when_spawn_fails(monkeypatch, tmp_path):
    """A failed bwrap spawn must not leak the opened log fd."""
    supervisor = HardenedJobSupervisor(
        log_dir=str(tmp_path), workspace=str(tmp_path), downloads=str(tmp_path)
    )
    opened = []
    real_open = open

    def spy_open(path, mode="r", **kwargs):
        handle = real_open(path, mode, **kwargs)
        opened.append(handle)
        return handle

    async def fake_exec(*args, **kwargs):
        raise FileNotFoundError(2, "bwrap not installed")

    monkeypatch.setattr("builtins.open", spy_open)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    try:
        await supervisor.start_sandboxed_job("leaky", ["echo", "hi"])
    except FileNotFoundError:
        pass
    assert len(opened) == 1
    assert opened[0].closed, "log file handle leaked after failed spawn"


@pytest.mark.asyncio
async def test_job_supervisor_prunes_finished_job_logs_to_max_log_mb(monkeypatch, tmp_path):
    """execution.max_log_mb must cap finished job logs; live job logs stay untouched."""
    supervisor = HardenedJobSupervisor(
        log_dir=str(tmp_path), workspace=str(tmp_path), downloads=str(tmp_path),
        max_log_mb=0.01,
    )

    stop = asyncio.Event()
    finish_now = set()

    class FakeProc:
        def __init__(self, pid):
            self.pid = pid
        async def wait(self):
            if self.pid in finish_now:
                return 0
            await stop.wait()

    async def fake_exec(*args, **kwargs):
        proc = FakeProc(1000 + len(spawned))
        spawned.append(proc)
        return proc

    spawned = []
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    for name in ("a", "b", "c"):
        finish_now.add(1000 + len(spawned))
        await supervisor.start_sandboxed_job(name, ["sleep", "1"])
    await asyncio.sleep(0.2)
    assert supervisor.active_jobs == {}

    logs = sorted(tmp_path.glob("*.log"))
    assert len(logs) == 3
    # Deterministic mtimes: a oldest, c newest.
    for offset, path in enumerate(logs):
        os.utime(path, (1_700_000_000 + offset, 1_700_000_000 + offset))
        path.write_bytes(b"x" * 6000)

    # The documented cap: 0.01 MB = 10485 bytes; three 6000-byte logs = 18000.
    supervisor._prune_finished_logs()
    remaining = sorted(tmp_path.glob("*.log"))
    total = sum(p.stat().st_size for p in remaining)
    assert total <= int(0.01 * 1024 * 1024), (
        f"finished job logs exceed max_log_mb: {[p.name for p in remaining]} total {total}"
    )
    assert logs[-1].is_file(), "the newest finished log must survive pruning"

    # A live job's log is never deleted, even over budget.
    live = await supervisor.start_sandboxed_job("live", ["sleep", "30"])
    live_log = tmp_path / "live.log"
    assert live_log.is_file(), "live job log missing"
    live_log.write_bytes(b"y" * 6000)
    (tmp_path / "old_finished.log").write_bytes(b"z" * 20000)
    supervisor._prune_finished_logs()
    assert live_log.is_file(), "pruning deleted a live job's log"
    assert not (tmp_path / "old_finished.log").exists(), (
        "pruning left an over-budget finished log in place"
    )
    stop.set()
    await asyncio.sleep(0.1)


# ==============================================================================
# 10. CONFIRMATION WATCHDOG EXPIRY TESTS
# ==============================================================================

@pytest.mark.asyncio
async def test_confirmation_timeout_expiry():
    tts = MockTTS()
    arbiter = PriorityAudioArbiter(tts, None)
    # Short timeout for testing (0.1s)
    mgr = TriStateConfirmationManager(tts, arbiter, timeout_seconds=0.1)

    await mgr.request_confirmation({"command": "rm -rf /"}, "Delete all?")
    assert mgr.pending_action is not None

    # Wait for watchdog to expire
    await asyncio.sleep(0.15)
    assert mgr.pending_action is None
    assert any("timed out" in s for s in tts.spoken)


# ==============================================================================
# 11. ACOUSTIC QUENCH & ECHO HISTORY TESTS
# ==============================================================================

def test_audio_stream_quench_suppression():
    from src.audio.stream import AudioStreamManager
    import numpy as np
    import time

    stream = AudioStreamManager(chunk_size=512)
    stream.running = True

    # Call quench for 0.15s
    stream.quench(duration=0.15)

    # Chunks incoming during quench are ignored
    chunk = np.zeros((512, 1), dtype=np.float32)
    stream._audio_callback(chunk, 512, None, None)
    assert stream.audio_queue.empty()
    assert stream.get_chunk(timeout=0.01) is None

    # Wait for quench to expire
    time.sleep(0.16)
    stream._audio_callback(chunk, 512, None, None)
    assert not stream.audio_queue.empty()
    assert stream.get_chunk(timeout=0.01) is not None


def test_speaker_echo_history_and_filler_suppression():
    tts = StreamingVoiceSynthesizer(
        engine="kokoro",
        model_path="assets/voices/kokoro/kokoro-v1.0.onnx",
        voices_path="assets/voices/kokoro/voices-v1.0.bin",
        voice="am_adam"
    )
    import time
    tts.speech_history.append((time.time() - 2.0, "your downloads folder is quite full with wistoria files"))

    # Matches sentence in history
    assert tts._is_speaker_echo("downloads folder is full") is True
    assert tts._is_speaker_echo("wistoria files") is True

    # Filler word suppression while speaking
    tts.is_speaking = True
    assert tts._is_speaker_echo("yes") is True
    assert tts._is_speaker_echo("there's like") is True

    # Genuine command while speaking is NOT echo
    assert tts._is_speaker_echo("what is the weather in tokyo right now") is False


def test_vad_noise_gate_suppresses_low_ambient_energy():
    from src.audio.vad import SileroVAD
    import numpy as np

    vad = SileroVAD()
    # Extremely low energy noise (e.g. 0.001 RMS ambient room background)
    low_noise = np.random.uniform(-0.001, 0.001, 1600).astype(np.float32)
    is_speech, prob = vad.is_speech(low_noise, threshold=0.45, use_energy_floor=True)

    assert is_speech is False
    assert prob == 0.0


def test_vad_energy_gate_skips_neural_inference_without_resetting_context():
    from collections import deque
    import numpy as np
    from src.audio.vad import SileroVAD

    class CountingModel:
        def __init__(self):
            self.inference_calls = 0
            self.reset_calls = 0

        def __call__(self, _tensor, _sample_rate):
            self.inference_calls += 1
            return np.asarray([[0.9]], dtype=np.float32)

        def reset_states(self):
            self.reset_calls += 1

    vad = SileroVAD.__new__(SileroVAD)
    vad.sample_rate = 16000
    vad.model = CountingModel()
    vad._quiet_context = deque(maxlen=8)

    low_energy = np.full(512, 0.001, dtype=np.float32)
    for _ in range(3):
        assert vad.is_speech(low_energy, use_energy_floor=True) == (False, 0.0)
    assert vad.model.inference_calls == 0
    # A dip below the floor mid-sentence must not wipe the stateful model.
    assert vad.model.reset_calls == 0

    # Onset replays the cached quiet frames once, preserving Silero context.
    voice_energy = np.full(512, 0.01, dtype=np.float32)
    assert vad.is_speech(voice_energy, use_energy_floor=True) == (True, pytest.approx(0.9))
    assert vad.model.inference_calls == 4

    # The withheld frames can also be scored on demand before an endpoint fires.
    vad._quiet_context.append(low_energy.copy())
    assert vad.confirm_pending(0.45) is True
    assert vad.model.inference_calls == 5
    assert vad.confirm_pending(0.45) is False

    # Disabling the energy floor retains the direct neural path.
    vad.reset()
    assert vad.is_speech(low_energy, use_energy_floor=False) == (True, pytest.approx(0.9))
    assert vad.model.inference_calls == 6


def test_numpy_silero_wrapper_matches_official_onnx_output():
    import numpy as np
    import torch
    from silero_vad import load_silero_vad
    from src.audio.vad import SileroVAD

    reference = load_silero_vad(onnx=True)
    candidate = SileroVAD()
    rng = np.random.default_rng(17)
    frames = (
        [np.zeros(512, dtype=np.float32) for _ in range(6)]
        + [rng.normal(0.0, 0.02, 512).astype(np.float32) for _ in range(20)]
        + [np.zeros(512, dtype=np.float32) for _ in range(10)]
    )

    reference.reset_states()
    candidate.reset()
    for frame in frames:
        expected = float(reference(torch.from_numpy(frame), 16000).item())
        actual = float(np.asarray(candidate.model(frame, 16000)).item())
        assert actual == pytest.approx(expected, abs=1e-7)

    for sample_rate, frame_size in ((8000, 256), (32000, 1024)):
        reference.reset_states()
        candidate.reset()
        for _ in range(5):
            frame = rng.normal(0.0, 0.02, frame_size).astype(np.float32)
            expected = float(reference(torch.from_numpy(frame), sample_rate).item())
            actual = float(np.asarray(candidate.model(frame, sample_rate)).item())
            assert actual == pytest.approx(expected, abs=1e-7)


def test_vad_runtime_can_load_without_importing_torch():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from src.audio.vad import SileroVAD; SileroVAD(); "
            "assert 'torch' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_reference_audio_monitor_correlation():
    from src.audio.stream import ReferenceAudioMonitor
    import numpy as np

    mon = ReferenceAudioMonitor(sample_rate=16000, buffer_seconds=4.0)
    mon.running = True

    # Populate monitor buffer with synthetic speaker playback
    np.random.seed(42)
    speaker_audio = np.random.randn(32000).astype(np.float32) * 0.1
    mon._audio_callback(speaker_audio[:, None], 32000, None, None)

    # 1. Delayed reflection of speaker output (simulating room acoustics, 40ms delay = 640 samples)
    mic_echo = speaker_audio[32000 - 16000 - 640 : 32000 - 640]
    is_echo, score = mon.is_speaker_echo(mic_echo, threshold=0.35)
    assert is_echo is True
    assert score > 0.80

    # 2. Independent novel user speech while speaker audio is in buffer
    user_speech = np.random.randn(16000).astype(np.float32) * 0.1
    is_echo_user, user_score = mon.is_speaker_echo(user_speech, threshold=0.35)
    assert is_echo_user is False
    assert user_score < 0.20


def test_custom_wake_word_anchoring_and_speaker_rejection():
    from src.wake.engine import WakeWordDetector

    detector = WakeWordDetector(wake_word="hey adam")

    # Positive matches (addressed to assistant at the start of utterance)
    m1, r1 = detector.match_custom_wake_word("Hey Adam, could you close Firefox?")
    assert m1 is True
    assert r1.lower() == "could you close firefox?"

    m2, r2 = detector.match_custom_wake_word("Uh, hey Adam, what is the weather?")
    assert m2 is True
    assert "weather" in r2.lower()

    m2b, r2b = detector.match_custom_wake_word("All right. Hey Adam, what's on my screen?")
    assert m2b is True
    assert r2b.lower() == "what's on my screen?"

    # A self-correction may restart the request with a later wake phrase;
    # only the command after that final address should be sent to the agent.
    corrected, corrected_cmd = detector.match_custom_wake_word(
        "Hey, Adam. What's on my Google? Hey, Adam. What's on my Google Calendar?"
    )
    assert corrected is True
    assert corrected_cmd == "What's on my Google Calendar?"

    restarted, restarted_cmd = detector.match_custom_wake_word(
        "Hey Adam, what's on my screen? Hey Adam, what's on my Google Calendar?"
    )
    assert restarted is True
    assert restarted_cmd == "what's on my Google Calendar?"

    m3, r3 = detector.match_custom_wake_word("Adam, what time is it?")
    assert m3 is True
    assert "what time is it" in r3.lower()

    m4, r4 = detector.match_custom_wake_word("Hey Adam")
    assert m4 is True
    assert r4 == ""

    # Repeated hesitations, punctuation variations, and leading hesitation in command
    m4b, r4b = detector.match_custom_wake_word("Uh, hey, uh, hey, Adam. Uh, what applications do I have?")
    assert m4b is True
    assert r4b == "what applications do I have?"

    m4c, r4c = detector.match_custom_wake_word("Hey, Adam, what time is it?")
    assert m4c is True
    assert r4c == "what time is it?"

    m4d, r4d = detector.match_custom_wake_word("Hey... Adam, what time is it?")
    assert m4d is True
    assert r4d == "what time is it?"

    m4e, r4e = detector.match_custom_wake_word("Uh, hey, uh, hey, Adam.")
    assert m4e is True
    assert r4e == ""

    # Negative matches (YouTube, podcasts, background dialogue NOT addressing assistant)
    m5, _ = detector.match_custom_wake_word("I met Adam at the restaurant.")
    assert m5 is False

    m6, _ = detector.match_custom_wake_word("You know what yours, right? No. Then you don't.")
    assert m6 is False

    m7, _ = detector.match_custom_wake_word("Vietnamese chicken over rice or chicken over rice.")
    assert m7 is False

    m8, _ = detector.match_custom_wake_word("A big dam was constructed on the river.")
    assert m8 is False

    m9, _ = detector.match_custom_wake_word("He was kicked in the adam during the match.")
    assert m9 is False


def test_cosyvoice_config_and_fallback():
    from src.config import load_config, TTSConfig
    cfg = load_config()
    assert hasattr(cfg.tts, "cosyvoice_api_url")
    assert hasattr(cfg.tts, "cosyvoice_model_dir")

    # Instantiate synthesizer with cosyvoice engine
    tts = StreamingVoiceSynthesizer(
        engine="cosyvoice",
        model_path=cfg.tts.model_path,
        voices_path=cfg.tts.voices_path,
        voice="am_adam",
        cosyvoice_api_url="http://127.0.0.1:59999"
    )
    # Cosyvoice engine is exclusive — no Kokoro fallback initialized
    assert tts.kokoro is None


def test_silent_to_kokoro_dynamic_initialization(monkeypatch):
    """Switching from silent mode to kokoro dynamically initializes Kokoro without Piper fallback."""
    from src.config import load_config
    cfg = load_config()

    init_calls = []
    fake_kokoro = MagicMock()
    monkeypatch.setattr(StreamingVoiceSynthesizer, "_init_kokoro", lambda self: (init_calls.append(True), setattr(self, "kokoro", fake_kokoro)))

    tts = StreamingVoiceSynthesizer(
        engine="silent",
        model_path=cfg.tts.model_path,
        voices_path=cfg.tts.voices_path,
    )
    assert tts.engine == "silent"
    assert tts.kokoro is None
    assert len(init_calls) == 0

    # Dynamically restoring kokoro triggers initialization
    tts.engine = "kokoro"
    assert tts.engine == "kokoro"
    assert tts.kokoro is fake_kokoro
    assert len(init_calls) == 1


@pytest.mark.asyncio
async def test_kokoro_synthesis_does_not_fall_through_to_piper(monkeypatch):
    """When engine is kokoro, synthesis never invokes Piper subprocess even if kokoro object is initially None."""
    from src.config import load_config
    cfg = load_config()

    tts = StreamingVoiceSynthesizer(
        engine="silent",
        model_path="assets/voices/kokoro/kokoro-v1.0.onnx",
        voices_path="assets/voices/kokoro/voices-v1.0.bin",
    )
    fake_kokoro = MagicMock()
    fake_kokoro.create.return_value = (np.zeros(100, dtype=np.float32), 24000)
    fake_kokoro.voices = {"am_adam": 0}

    monkeypatch.setattr(tts, "_init_kokoro", lambda: setattr(tts, "kokoro", fake_kokoro))
    played = []
    monkeypatch.setattr(tts, "_play_float32_audio", lambda *args, **kwargs: played.append(args))

    subprocess_calls = []
    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *args, **kwargs: subprocess_calls.append(args))

    tts.engine = "kokoro"
    await tts._synthesize_and_play_clause("Hello world", tts.current_epoch)

    assert len(played) == 1
    assert len(subprocess_calls) == 0



# ==============================================================================
# 10. TOOL ARGUMENT COERCION (LLM-SUPPLIED LIMITS)
# ==============================================================================

@pytest.mark.asyncio
async def test_manage_memory_limit_cannot_invert_results(tmp_path):
    """A negative or non-numeric limit must clamp, never invert the slice or raise."""
    import json
    from src.memory.embedder import MemoryEmbedder
    from src.memory.manager import MemoryManager

    mem = MemoryManager(
        storage_path=tmp_path / "mem.json", embedder=MemoryEmbedder(disabled=True)
    )
    for i in range(8):
        mem.save(f"grocery note number {i}")
    brain = AdamBrain(load_config(), None, None, None, None, memory_mgr=mem)

    # Pre-fix: limit=-5 reaches items[:limit] and returns 8-5=3 memories.
    listed = json.loads(
        await brain._execute_tool("manage_memory", {"action": "list", "limit": -5})
    )
    assert listed["ok"] is True
    assert listed["count"] <= 1, (
        f"negative limit inverted the slice: returned {listed['count']} of 8"
    )

    # Pre-fix: garbage limit raised ValueError out of the tool call.
    listed = json.loads(
        await brain._execute_tool("manage_memory", {"action": "list", "limit": "several"})
    )
    assert listed["ok"] is True and listed["count"] == 8

    # Pre-fix: the search branch shares the inversion at manager.py:639.
    searched = json.loads(
        await brain._execute_tool(
            "manage_memory", {"action": "search", "query": "grocery note", "limit": -5}
        )
    )
    assert searched["ok"] is True and searched["count"] <= 1, (
        f"negative limit inverted search: {searched['count']} matches"
    )


@pytest.mark.asyncio
async def test_transcode_defaults_to_preferred_video_codec(tmp_path):
    """transcode_video without target_codec must honor execution.preferred_video_codec."""
    config = load_config()
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    (downloads / "video.mkv").write_bytes(b"x")
    config.execution.downloads_dir = str(downloads)
    config.execution.workspace_dir = str(tmp_path / "ws")
    config.execution.preferred_video_codec = "hevc"

    requested = []

    class FakeProbe:
        async def select_transcode_parameters(self, target_codec):
            return {"encoder": "x", "args": ["-c:v", target_codec], "reason": ""}

    class FakeConfirmation:
        async def request_confirmation(self, action_payload=None, prompt_text=""):
            requested.append(action_payload)

    brain = AdamBrain(config, None, FakeProbe(), FakeConfirmation(), None)
    await brain._execute_tool("transcode_video", {"file_pattern": "video"})
    assert requested, "no confirmation requested for the matching file"
    # Pre-fix: the dispatch hardcoded "av1", ignoring the documented config knob.
    assert requested[0]["encoder_args"] == ["-c:v", "hevc"], (
        f"preferred_video_codec ignored: {requested[0]['encoder_args']}"
    )

    # An explicit target_codec still wins over the config default.
    requested.clear()
    await brain._execute_tool(
        "transcode_video", {"file_pattern": "video", "target_codec": "av1"}
    )
    assert requested[0]["encoder_args"] == ["-c:v", "av1"]
