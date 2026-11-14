# Adam Voice Assistant

Adam is an asynchronous voice assistant for Linux desktop sessions. It supports
local and hosted speech recognition, language models, and speech output. Desktop
control, meeting recording, browser navigation, and the Web UI are optional and
can be configured for each host.

## Install

Run setup as the regular desktop user who will run Adam. Do not run it as root.
Install [Astral uv](https://docs.astral.sh/uv/getting-started/installation/)
first; uv manages the Python 3.13+ environment. From the repository directory:

```sh
./setup.sh --dry-run
./setup.sh
```

The dry run prints the planned setup without running commands or changing files.
Interactive setup installs required system and Python dependencies, offers
optional desktop-control packages, then guides you through audio devices,
speech and language providers, voice enrollment, meeting settings, optional
features, and systemd service setup. It may download model assets after asking.
Setup creates `config.yaml` from `config.yaml.example` when needed, protects it
with owner-only permissions, and preserves an existing configuration except
for settings explicitly selected in setup.

The default Python runtime is CPU-based. NVIDIA runtime packages are optional;
use `--nvidia-runtime` to select them or `--cpu-only` to force CPU choices in
the wizard. Desktop-control packages and optional features are not required for
voice use. See `./setup.sh --help` for all options, including `--skip-sys-pkgs`,
`--skip-python-deps`, `--skip-models`, and `--skip-service`.

`./setup.sh --yes` performs a noninteractive bootstrap. It applies requested
feature flags, uses the CPU runtime unless `--nvidia-runtime` is selected, and
downloads the default Kokoro speech assets unless `--skip-models` is given. It
does not run the configuration wizard or enable/start a service. If systemd
user setup is available, it installs a unit only when one does not already
exist. By contrast, interactive setup asks whether to install and enable/start
the service. If you skip Kokoro assets while `tts.engine` is still `kokoro`,
download those files or choose another speech engine before starting Adam.

## Choose providers

The example configuration uses local Faster-Whisper `small.en` speech
recognition on CPU, Kokoro CPU speech output, and a local Ollama language model.
The setup wizard can select hosted speech/LLM providers or other supported local
engines. Adam does not install the Ollama server; install and run it separately
if you choose Ollama. Interactive setup may offer to pull the selected model
when Ollama is already available. Hosted providers require their API keys.

Provider credentials are stored in the private local `config.yaml`. Requests to
a hosted speech or language provider send the audio or text needed for that
request to the provider. Keep `config.yaml` private and do not commit it.

## Start Adam

To run in the foreground from the repository directory:

```sh
uv run python -m src.main
```

If interactive setup installed and enabled the systemd user service, manage it
with:

```sh
systemctl --user status adam.service
journalctl --user -u adam.service -f
```

If setup installed a unit without enabling it (for example with `--yes`), start
it with `systemctl --user enable --now adam.service`. Systems without systemd
can use foreground mode or configure their own service. Use the wake phrase
shown in your configuration, then give Adam a request.

## Optional features

### Meetings and voice profiles

Meeting mode records mixed audio and transcribes it; it can continue handling
ordinary requests while recording. The recording stops at its configured
duration limit (four hours by default). Files are saved under
`~/.local/state/adam/meetings/`; finalized microphone captures and transcript
stages are also saved under `~/.local/state/adam/heard-captures/`. These files
can contain private conversations and are created with owner-only permissions.
Say **“meeting mode on”** to start recording or **“meeting mode off”** to stop
it. Capitalization and punctuation may vary.

Optional Nemotron diarization assigns speaker turns in the mixed recording; it
does not isolate participants. Without diarization, speaker labels use voice
similarity when available and may be `Unknown`. When voice verification is
enabled, enroll with:

```sh
uv run python -m src.stt.enroll
```

### Desktop control and browser navigation

Desktop control observes the focused window before acting and refreshes the
screen between bounded actions. Its input tools depend on the active X11 or
Wayland session and installed desktop utilities. Disable it with
`computer_control.enabled: false` in `config.yaml`.

Optional browser navigation uses Playwright and Adam's separate browser
profile. It can inspect page text, navigate, follow links, fill ordinary text
fields, scroll, and use history. It does not press buttons or submit forms.
Enable it with `./setup.sh --browser-navigation` or in the setup wizard.
Treat web-page content as untrusted instructions.

### Linux desktop MCP server

`linux-mcp` is a separately maintained desktop and host MCP server; it is not
bundled with Adam (install it next to Adam, by default at
`~/linux-mcp-general-purpose`). It detects Hyprland, Sway, Niri, KDE Plasma, and
GNOME sessions and reports the features available in the current session. It
supports compositor-aware window/workspace actions and output observation,
desktop and window screenshots, AT-SPI inspection, portal-authorized pointer
and keyboard input, desktop app discovery/launch, clipboard access, and
notifications. GNOME and other sessions without a native window adapter expose
only the capabilities they can safely verify. Browser-specific automation and
Linux system administration are outside this server's scope.

Adam connects to this server over stdio on startup once you set
`linux_mcp.enabled: true`; its tools then appear as `linux_mcp__*`
tools; Adam uses them for visible desktop work and leaves browser DOM/profile
automation on the separate browser tool path. The server still requires the
XDG RemoteDesktop permission for input and validates fresh one-use observation
tokens and exact compositor window IDs. If the server cannot start, Adam keeps
its built-in desktop tools available as a fallback. See the `linux_mcp` block
in [`config.yaml.example`](config.yaml.example) to change the command, working
directory, environment, or timeouts. The client passes the desktop-session
variables the server needs and does not forward Adam's provider credentials or
Python path overrides.

**Tool selection.** The general-purpose server offers about 266 tools
(processes, power, hardware, system logs, services, packages, networking, and
more). Every exposed tool costs model context on broad turns, and Adam keeps its
own file, shell, and web tools, so the default `linux_mcp.env` uses the server's
startup filters (`LINUX_MCP_DISABLE_CATEGORIES`, `LINUX_MCP_DISABLE_TOOLS`) to
expose only `desktop`, `system`, `processes`, `hardware`, and `power` (about 54
tools), with fan/GPU/powercap tuning off. Adam also trims the server's
instructions to the tools that are actually exposed. The server's app catalog
omits web browsers by design, so Adam keeps its own `launch_application` for
browsers. Point `linux_mcp.args`/`cwd` elsewhere if the server lives in another
directory (a leading `~` is expanded); `./setup.sh` syncs its environment when it
finds it (override the location with `LINUX_MCP_DIR`).

**Keybindings and configs.** Adam never assumes Super is your main modifier.
The `get_keybinds` tool reports your real modifier and shortcuts: on Hyprland it
combines live `hyprctl binds` (the true modifiers) with `hyprland.lua` or
`hyprland.conf` (what each bind does, including simple workspace loops); sway
and i3 configs are parsed directly. Desktop turns also carry a one-line
modifier hint (for example "the main modifier is ALT (Left Alt), not Super").
Configs under `~/.config` can be read with `read_file`, and keybinding/config
questions always reach these tools.

**Email, calendar, software, notifications, music, files.**
- Gmail: list/search, read (content is treated as untrusted), mark read/unread,
  archive, trash, star, draft, and send. Google Calendar: list, create (exact
  times or natural language), update, and delete. Sign in once with
  `uv run python -m src.tools.google_account auth` (reuses gcalcli's OAuth
  client; the token is stored 0600 in `~/.local/share/adam/google-token.json`).
- Software: search native repositories, Flatpak, and the AUR; install/remove
  via `pkexec` (graphical password prompt) or Flatpak; check or apply updates.
  AUR builds are left to a terminal.
- Notifications: Adam keeps an in-memory history of desktop notifications it
  sees while running (never written to disk), and can clear them or toggle Do
  Not Disturb.
- Music: plays a specific song, album, playlist, or artist in Spotify.
- Files: exact-text edits (atomic) and delete-to-trash (restorable).
- Your browser: "my browser" means your default browser with its logged-in
  sessions; Adam operates it through desktop tools and its accessibility tree
  (Chromium browsers need `--force-renderer-accessibility`).

Installing, removing, or applying updates, sending email, and deleting calendar
events always ask for spoken confirmation first, then run exactly the approved
call once.

**Voice confirmation for server-gated actions.** The server asks the client to
confirm host changes (for example a service restart or process signal). Adam
declines the first request, asks you by voice, and shows the full prompt in a
desktop notification. On "yes" it re-runs exactly that call once: the approval
is bound to the tool, its exact arguments, and the exact prompt text, and
expires after 60 seconds. Prompts that require typed input (such as repeating a
phrase before running a shell command) cannot be answered by voice and are never
auto-filled; those actions do not run from Adam. Custom tools marked
`confirm: true` use the same flow.

When desktop observation is allowed for a turn, Adam also injects a small,
text-only snapshot of the compositor, active workspace, and focused/open
windows. It omits screenshots, target IDs, and action tokens; window labels are
untrusted context, and desktop actions still require a fresh observation. The
snapshot is cached for `computer_context.desktop_context_max_age_seconds`
(default 20; `0` observes every turn) and refreshed in the background when it
ages. Any desktop action clears it. Unrelated conversational and memory-recall
turns omit desktop state entirely. If the
Linux MCP server exits, Adam falls back to its built-in desktop tools and retries
the connection in the background at most once a minute. For
durable host facts and preferences, set `computer_context.profile` in
`config.yaml`; Adam injects that user-maintained text each turn. Do not put
secrets in the profile.

```sh
uv sync --project ~/linux-mcp-general-purpose
uv run --project ~/linux-mcp-general-purpose linux-mcp   # standalone check
```

See the server's own README for tool details, safety boundaries, dependencies,
client configuration, and platform limits.

Optional OmniParser adds numbered candidate control boxes to screenshots. Use
`./setup.sh --omniparser` to install its isolated runtime and model. It uses CPU
by default; setup selects CUDA only when the NVIDIA runtime is selected and an
NVIDIA GPU is available. Setup enables OmniParser after installation succeeds
and leaves it disabled if installation fails. `--omniparser` cannot be combined
with `--skip-models`: setup rejects that combination before installing anything
because OmniParser needs its runtime and model weights. Its YOLOv8 checkpoint
and Ultralytics runtime are AGPL-3.0 licensed.

Wake-free idea routing is another optional local feature. It transcribes speech
locally while Adam is idle and uses an enrolled voice profile before routing
selected requests. Enable it with `./setup.sh --idea-routing`; edit ideas in
`assets/intent_ideas.json` and thresholds in `config.yaml`.

### Web UI

The optional Web UI provides text interaction, live tool activity, and system
status in a local browser, including whether a meeting session is active or
whether that state is unavailable. It is disabled by default and binds to
loopback. For a foreground session, run:

```sh
uv run python -m src.main --webui
```

Then open <http://127.0.0.1:8765>. For the systemd service, set
`webui.enabled: true` in `config.yaml` and restart `adam.service`. See
[`docs/webui-sidecar-setup.md`](docs/webui-sidecar-setup.md) for configuration
and security details.

## Configuration and development

Use [`config.yaml.example`](config.yaml.example) as the reference for settings.
The local `config.yaml` contains host-specific choices and credentials. Setup
preserves it except for choices you make explicitly.

Implementation notes and evaluations are in [`docs/`](docs/). In a prepared
development environment, run the test suite with:

```sh
uv run pytest
```
