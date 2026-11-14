# Adam repository guide

## Project shape

Adam is a Python 3.13+ asynchronous Linux voice and desktop assistant. It can use local or hosted speech/model providers, call tools, speak responses, and optionally run continuously in meeting mode. Hardware, desktop environment, provider, and optional features vary by host; preserve those configuration choices.

Use this map before assigning work:

| Area | Main paths | Responsibility |
| --- | --- | --- |
| Startup and assembly | `src/main.py`, `src/runtime.py`, `src/config.py` | Process lifecycle, component wiring, configuration schema and defaults |
| Model loop and providers | `src/llm/brain.py`, `src/llm/provider.py`, `src/llm/tools.py`, `src/llm/speculative.py` | Conversation/tool loop, provider selection and reliability, tool schemas, speculative behavior |
| Audio and speech | `src/audio/`, `src/wake/`, `src/stt/`, `src/tts/` | Capture, VAD, wake word, transcription, speaker checks, diarization, speech output |
| Tool implementations | `src/tools/` | Desktop, browser, filesystem, web, reminders, calendars, telemetry, and other assistant tools |
| Desktop observation and control | `src/tools/desktop.py`, `src/tools/computer_control.py`, `src/tools/observe_desktop.py`, `src/tools/ocr.py`, `src/tools/desktop_agent.py`, `src/tools/omniparser.py` | Screen observation, grounding, bounded input, and visual task flow |
| Memory and routing | `src/memory/`, `src/intent/`, `src/arbiter/` | Persistent retrieval, idea routing, and action/confirmation decisions |
| Skills and UI sidecar | `src/skills/`, `sidecar/` | Runtime skill loading and optional local web UI/control bridge |
| Configuration and setup | `config.yaml.example`, `setup.sh`, `systemd/` | User configuration example, installer, and service templates |
| Tests and evaluations | `tests/`, `tools/`, `docs/` | Automated checks, repeatable evaluations, design notes, and implementation records |

The usual request path is microphone/wake/VAD → transcription and speaker policy → `AdamBrain` in `src/llm/brain.py` → provider and tool loop → tool execution → spoken or notification response. Desktop requests may add accessibility, browser/DOM, screenshot, OCR, and optional OmniParser evidence. Trace the actual path before changing a single component in isolation.

## Orchestrator and subagents

The configured primary Codex thread is `gpt-6.1-sol` at high reasoning. The user-level Codex configuration sets spawned agents to `gpt-6-luna` at xhigh reasoning. Unless the user requests otherwise, let spawned agents inherit those defaults rather than overriding their model or effort.

The main thread owns the user’s goal, plan, task boundaries, integration, requested verification, and final response. It should proactively delegate when independent, bounded work can materially improve speed or coverage; the user does not need to ask for delegation explicitly. Keep short, sequential, tightly coupled, or shared-state work in the main thread.

Good delegation patterns for this codebase:

- Ask an explorer to trace one request path (for example, browser navigation from `src/llm/brain.py` through `src/tools/browser_navigation.py`) and return entry points, relevant symbols, and file/line references.
- Ask separate read-only agents to inspect independent areas such as provider behavior, memory retrieval, and desktop screenshot grounding.
- Ask a reviewer to inspect a defined diff for correctness, privacy/safety regressions, platform regressions, and missing error handling. Request actionable findings with file/line references, not a general quality score.
- Split implementation only when ownership is clean: state exact files for each agent, ensure no two agents edit the same file, and have the main thread integrate the results.
- Assign test execution only when the user asks for testing or verification. Then keep the test task focused on the changed behavior and report exact commands and outcomes.

Use these boundaries when splitting larger requests:

| Workstream | Good bounded assignment | Keep coordinated by the main thread |
| --- | --- | --- |
| Provider/model reliability | Trace one provider or timeout path in `src/llm/provider.py`; inspect matching cases in `tests/test_provider_timeouts.py` or `tests/test_brain_tool_round_trip.py`. | Changes to provider interfaces, retry policy, or the central loop in `src/llm/brain.py` |
| Audio/STT | Map one stage in `src/audio/` or `src/stt/`; identify lazy-loading, cancellation, and device assumptions. | End-to-end audio lifecycle through `src/main.py` and `src/runtime.py` |
| Memory/intent | Inspect retrieval or routing independently in `src/memory/` or `src/intent/`; identify its focused tests such as `tests/test_memory.py` or `tests/test_idea_router.py`. | Changes that alter when a request wakes Adam or authorizes a tool action |
| Desktop/vision | Review one boundary such as screenshot scope, OCR evidence, or bounded input in `src/tools/`; return the relevant fixture/tests such as `tests/test_screenshot_scope.py` or `tests/test_computer_control.py`. | Shared screenshot/action sequencing, focused-window privacy, and live GUI experiments |
| Web UI sidecar | Inspect `sidecar/` and `tests/test_sidecar.py` as a self-contained surface. | Authentication, daemon turn ownership, and changes that cross into `src/runtime.py` |
| Documentation/research | Verify a specific option or behavior against project docs or official upstream docs; return exact links/locations and uncertainty. | Deciding product behavior or editing code based only on unverified notes |

For every subagent task, specify the question or files, whether edits are allowed, and the expected deliverable. Prefer read-only exploration before parallel edits. Wait for requested agents, inspect their evidence in the current checkout, reconcile disagreements, and do not repeat claims that cannot be confirmed. Treat their code changes as unreviewed until the main thread examines the diff.

Avoid delegating two tasks that depend on each other, asking multiple agents to edit shared control-flow files such as `src/llm/brain.py`, `src/runtime.py`, or `src/config.py`, and spawning agents for work that is faster to do directly. Subagents consume additional model and tool usage.

## Change boundaries and project conventions

- Read the relevant implementation, tests, and `config.yaml.example` before changing behavior. Follow existing async, typing, error-handling, and configuration patterns instead of introducing a parallel framework.
- Keep machine- and host-specific behavior configurable. Preserve CPU-only operation and optional extras; do not make NVIDIA, Vulkan, a particular compositor, browser, OCR engine, or local model a hard requirement for shared code.
- Treat `src/config.py` and `config.yaml.example` as a pair when adding configuration. Do not read out, commit, or include secrets from a local `config.yaml`; use the example file for documented defaults.
- Keep provider behavior in `src/llm/provider.py`, assistant/tool-loop behavior in `src/llm/brain.py`, schemas and dispatch in their existing tool modules, and component construction in `src/runtime.py` unless tracing shows the responsibility belongs elsewhere.
- Preserve cancellation, interruption, timeout, and cleanup paths in async/audio/tool code. Avoid unbounded waits, eager loading of heavy optional models, or loading a second copy of an already resident model without evidence it is necessary.
- Prefer narrow interfaces and tool-specific validation. Do not weaken confirmation, scope, permission, or input validation to make a demo pass.
- For desktop control, ground every input in current observations. `computer_control` actions must use the latest screenshot’s target IDs, remain bounded, and obtain a fresh screenshot between actions. Respect focused-window scope and existing safeguards for purchases, form submissions, and private content.
- Keep tests deterministic and offline where practical. Prefer mocked providers, synthetic audio, disposable pages, and fixtures over a live microphone, personal recordings, the user’s regular browser profile, or unrelated desktop content.
- Do not install OS packages, download model weights, alter system services, or run live microphone/desktop/provider experiments unless the user asks for that operational work.

## Worktree and file ownership

- Start by checking `git status` and the relevant diff. This checkout may contain user changes; do not reset, stash, overwrite, or “clean up” unrelated modified or untracked files.
- Before editing a file that already has local changes, inspect that file’s diff and preserve the user’s edits. Keep a subagent’s edits confined to its assigned files.
- Do not create commits or change branches unless requested. Keep generated audio, transcripts, screenshots, model weights, and machine-specific config out of source changes.
- When a change spans layers, map the call path first and assign one owner per shared interface. Have the main thread review the full diff for schema/config consistency and behavior across callers.

## Commands and verification

This project uses `uv`; pytest is configured to discover tests under `tests/` with the repository root on `PYTHONPATH`.

```sh
uv run python -m src.main                 # foreground assistant; operational, not a routine check
uv run pytest tests/test_computer_control.py  # example focused test; run only when asked to verify
uv run pytest                             # full suite, only when the user asks for it
uv run python tools/evaluate_idea_router.py  # focused evaluation, when requested for routing work
```

Do not run tests merely because code changed. When verification is requested, begin with the smallest relevant test selection; broaden only if the requested scope or a failure justifies it. Do not start the assistant or a systemd service as a substitute for a targeted test. Report what was and was not run.

## Documentation and final handoff

- Use `README.md` for user-facing setup and feature behavior. Use focused notes in `docs/` for implementation context, and check their dates before treating observations as current facts.
- Update documentation when a user-visible option, setup path, safety boundary, or command changes; avoid copying volatile benchmark results into evergreen instructions.
- Finish with a concise summary of the behavior changed, the principal files affected, requested verification results, and any unresolved issue. For reviews, lead with concrete findings and their impact.
