# Improvement log

Loop state for the auto-improve branch. One focused fix per iteration.

## Backlog

(verified candidates pending next iterations)
- [P3] `src/main.py:2172-2176` `AWAITING_CONFIRMATION` consumes a barge-in answer without checking `pending_barge_in_speaker_verified`, unlike the idle path (`main.py:1507-1524`). Needs careful verification of intent before touching confirmation policy.

## Done

- meeting.py `stop()`/`_stop_locked` joined `_audio_thread`/`_segment_thread` with no timeout: a `process_segment` wedged on STT/diarize hung `stop()` forever and poisoned `_lifecycle_lock`, so `start()` then always raised "Meeting session is transitioning" — meeting mode bricked for the process. Offline repro: stuck callback → stop never returned, start raised. Now joins are bounded (10s cap, module constant) and each worker binds to its session generation's queues, so an orphaned wedged worker can't drain or transcribe into a later session. Proven by `tests/test_meeting.py::test_meeting_stop_survives_wedged_segment_worker` (wedged callback, bounded stop, fresh session records normally after release).
- stream.py `record_utterance` spun `get_chunk(timeout=0.1)` to the full `max_duration` (60s) after `AudioStreamManager.stop()`, holding `_vad_lock` through shutdown (repro: 8s spin with `max_duration=8`). Loop now exits on `not self.running` with endpoint reason `stream_stopped`. Proven by `tests/test_audio_stream.py::test_record_utterance_returns_promptly_when_stream_stops`.

- 0f0f7d3 `src/main.py:2351` `AdamDaemon.shutdown` never stopped an active `MeetingSession`: Ctrl-C mid-meeting left the WAV header unfinalized and never wrote the `session.json` summary. Now stops the session (bounded 10s join in a daemon thread, so a wedged transcription worker can't hang the signal handler) before closing the mic. Proven by `tests/test_meeting.py::test_shutdown_stops_active_meeting_session`. Full suite: 1098 passed.
- 4bc35d2 `src/tools/math_calc.py:38` `_eval_node` allowed unbounded `**`: `9**9**9**9` grinds the tool worker thread forever (also hung the pytest process pre-fix, proving the hazard). Exponent ≤1000 and |base| ≤1e15 enforced before computing, exponent evaluated first so nested powers hit the bound. Proven by `tests/test_personal_assistant_tools.py::test_calculate_math_rejects_exponent_bombs` (isolated subprocess, timeout=10; `10**500` still works). Full suite: 1097 passed.

- 24a92dd `src/llm/provider.py:702,754` `_chat_anthropic`/`_chat_gemini` hardcoded `ClientTimeout(total=45)`, ignoring `request_timeout_seconds`/`vision_request_timeout_seconds` (openai_compatible honors them). Now computed via `_request_timeout_seconds` like the compatible path. Proven by `tests/test_provider_timeouts.py::test_anthropic_and_gemini_requests_apply_configured_timeouts` (fake session captures timeout; text 17 / vision 73). Full suite: 1096 passed.
- 25319a2 `src/tools/weather.py:16` `get_weather_report` called blocking `urllib.request.urlopen` inside an async function, stalling the whole event loop (voice pipeline). Fetch moved to a module-level `_fetch_weather_json` run via `asyncio.to_thread` under `asyncio.wait_for(timeout=8.0)`; report text and error branch unchanged. Proven by `tests/test_personal_assistant_tools.py::test_weather_report_does_not_block_event_loop` (blocking fake `urlopen`, heartbeat ticks must advance). Full suite: 1094 passed.

- 04e48e3 `src/tools/custom.py:162` `_extract_schema`: the Literal check parsed as `(... or ...) if "typing" in globals() else False` and `typing` was never imported, so the condition was always False and `Literal["fast","slow"]` parameters lost their enum. Fixed by importing `Literal` and checking `origin is Literal`. Proven by `tests/test_custom_tools.py::test_python_tool_literal_annotation_becomes_enum_schema`. Full suite: 1093 passed.
- 5593a64 `src/tools/custom.py:312` `interpolate_command_params` replaced placeholders one at a time, so a value containing another placeholder was re-expanded outside its quoting (`a="{b}"` + `b="x; touch ..."` produced an unquoted `;`). Now single-pass regex substitution over `{key}` placeholders. Proven by `tests/test_custom_tools.py::test_interpolate_command_params_does_not_reexpand_values` (string-only assertions, never executed). Full suite: 1092 passed.
