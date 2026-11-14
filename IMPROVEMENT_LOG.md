# Improvement log

Loop state for the auto-improve branch. One focused fix per iteration.

## Backlog

(none verified yet — hunt next in src/tools/ network/exec paths, src/llm/provider.py timeouts/retries, sidecar/ request handling, main.py task cleanup)

## Done

- 24a92dd `src/llm/provider.py:702,754` `_chat_anthropic`/`_chat_gemini` hardcoded `ClientTimeout(total=45)`, ignoring `request_timeout_seconds`/`vision_request_timeout_seconds` (openai_compatible honors them). Now computed via `_request_timeout_seconds` like the compatible path. Proven by `tests/test_provider_timeouts.py::test_anthropic_and_gemini_requests_apply_configured_timeouts` (fake session captures timeout; text 17 / vision 73). Full suite: 1096 passed.
- 25319a2 `src/tools/weather.py:16` `get_weather_report` called blocking `urllib.request.urlopen` inside an async function, stalling the whole event loop (voice pipeline). Fetch moved to a module-level `_fetch_weather_json` run via `asyncio.to_thread` under `asyncio.wait_for(timeout=8.0)`; report text and error branch unchanged. Proven by `tests/test_personal_assistant_tools.py::test_weather_report_does_not_block_event_loop` (blocking fake `urlopen`, heartbeat ticks must advance). Full suite: 1094 passed.

- 04e48e3 `src/tools/custom.py:162` `_extract_schema`: the Literal check parsed as `(... or ...) if "typing" in globals() else False` and `typing` was never imported, so the condition was always False and `Literal["fast","slow"]` parameters lost their enum. Fixed by importing `Literal` and checking `origin is Literal`. Proven by `tests/test_custom_tools.py::test_python_tool_literal_annotation_becomes_enum_schema`. Full suite: 1093 passed.
- 5593a64 `src/tools/custom.py:312` `interpolate_command_params` replaced placeholders one at a time, so a value containing another placeholder was re-expanded outside its quoting (`a="{b}"` + `b="x; touch ..."` produced an unquoted `;`). Now single-pass regex substitution over `{key}` placeholders. Proven by `tests/test_custom_tools.py::test_interpolate_command_params_does_not_reexpand_values` (string-only assertions, never executed). Full suite: 1092 passed.
