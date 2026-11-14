"""Async stdio client for the standalone Linux desktop MCP server."""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import time
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import MCPError

from src.llm.tools import CanonicalTool


TOOL_PREFIX = "linux_mcp__"
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_DESKTOP_ENVIRONMENT_KEYS = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG",
    "DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY",
    "XDG_RUNTIME_DIR", "XDG_SESSION_TYPE", "XDG_CURRENT_DESKTOP",
    "XDG_SESSION_DESKTOP", "DESKTOP_SESSION", "XDG_CONFIG_HOME",
    "XDG_CONFIG_DIRS", "XDG_DATA_HOME", "XDG_DATA_DIRS",
    "DBUS_SESSION_BUS_ADDRESS", "AT_SPI_BUS_ADDRESS",
    "HYPRLAND_INSTANCE_SIGNATURE", "SWAYSOCK", "I3SOCK", "NIRI_SOCKET",
    "KDE_SESSION_VERSION", "KDE_FULL_SESSION", "QT_QPA_PLATFORM",
    "QT_QPA_PLATFORMTHEME", "GDK_BACKEND", "GTK_MODULES",
})
_MUTATING_TOOLS = {
    "focus_window", "close_window", "resize_window", "minimize_window",
    "maximize_window", "switch_workspace", "move_window_to_workspace",
    "pointer_action", "keyboard_action", "launch_app", "write_clipboard",
    "send_notification",
}


@dataclass(frozen=True)
class LinuxMCPToolResult:
    """Normalized MCP result for Adam's existing tool loop."""

    message: str
    status: str = "ok"
    dispatched: bool | None = None
    image: bytes | None = None
    structured_content: dict[str, Any] | None = field(
        default=None, compare=False, repr=False
    )
    # Set when the server asked for confirmation and the call was declined so
    # Adam can ask the user; the action did not run.
    confirmation: "LinuxMCPConfirmationRequest | None" = field(
        default=None, compare=False, repr=False
    )


# How long a spoken "yes" stays valid for re-running the exact approved call.
CONFIRMATION_APPROVAL_TTL_SECONDS = 60.0


@dataclass(frozen=True)
class LinuxMCPConfirmationRequest:
    """A server-side confirmation prompt captured during a declined tool call."""

    exposed_name: str
    arguments: dict[str, Any]
    message: str
    # Only yes/no schemas can be answered by voice. Prompts that also require
    # typed values (for example a phrase to repeat) need a typing MCP client.
    voice_answerable: bool
    boolean_fields: tuple[str, ...] = ()


_INSTRUCTION_TOOL_ID = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")
_DESKTOP_GUIDANCE_TERMS = re.compile(
    r"\b(?:desktop|windows?|workspaces?|outputs?|pointer|keyboard|touch|snapshots?|tokens?|"
    r"observ(?:e|ation|ations)|screenshots?|accessibility|AT-SPI|compositor|clipboard|"
    r"notifications?|consent)\b",
    re.IGNORECASE,
)
# The server describes every tool it can offer. Adam injects these instructions
# into every turn, so keep them small and about tools that are actually exposed.
MAX_INSTRUCTION_CHARS = 4000


def relevant_server_instructions(instructions: str, exposed_names: set[str]) -> str:
    """Keep only server guidance about exposed tools or desktop interaction rules."""
    text = re.sub(r"\s+", " ", str(instructions or "")).strip()
    if not text:
        return ""
    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        identifiers = set(_INSTRUCTION_TOOL_ID.findall(sentence))
        if identifiers:
            keep = bool(identifiers & exposed_names)
        else:
            keep = bool(_DESKTOP_GUIDANCE_TERMS.search(sentence))
        if keep:
            kept.append(sentence)
    result = " ".join(kept)
    if len(result) > MAX_INSTRUCTION_CHARS:
        result = result[:MAX_INSTRUCTION_CHARS].rsplit(" ", 1)[0] + " …"
    return result


def _canonical_arguments(arguments: dict[str, Any]) -> str:
    return json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)


def _boolean_only_schema(schema: Any) -> tuple[bool, tuple[str, ...]]:
    """Return (voice_answerable, boolean field names) for an elicitation schema."""
    if not isinstance(schema, dict):
        return False, ()
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        return False, ()
    booleans: list[str] = []
    for name, spec in properties.items():
        if not isinstance(spec, dict) or spec.get("type") != "boolean":
            return False, ()
        booleans.append(str(name))
    return True, tuple(booleans)


class LinuxMCPClient:
    """Keep one configured MCP server session alive for the Adam daemon lifetime."""

    def __init__(self, config: Any = None) -> None:
        self.config = config
        self.enabled = bool(getattr(config, "enabled", False))
        self.project_root = Path(__file__).resolve().parents[2]
        self._owner_task: asyncio.Task | None = None
        self._owner_stop: asyncio.Event | None = None
        self._session: ClientSession | None = None
        self._call_lock = asyncio.Lock()
        # The tool call currently awaiting the server (calls are serialized).
        self._active_call: tuple[str, dict[str, Any]] | None = None
        self._captured_confirmation: LinuxMCPConfirmationRequest | None = None
        # One-shot approvals: (tool, canonical args, prompt) -> expiry (monotonic).
        self._approvals: dict[tuple[str, str, str], float] = {}
        self._tools: list[CanonicalTool] = []
        self._tool_names: dict[str, str] = {}
        self.instructions = ""
        self.raw_instructions = ""

    @property
    def connected(self) -> bool:
        return self._session is not None

    def get_tools(self) -> list[CanonicalTool]:
        return list(self._tools) if self.connected else []

    def has_tool(self, name: str) -> bool:
        return self.connected and name in self._tool_names

    def _server_parameters(self) -> StdioServerParameters:
        command = str(getattr(self.config, "command", "uv") or "uv").strip()
        args = list(getattr(self.config, "args", []) or [])
        configured_cwd = Path(str(getattr(self.config, "cwd", ".") or ".")).expanduser()
        cwd = configured_cwd if configured_cwd.is_absolute() else self.project_root / configured_cwd
        # Pass only the session and user paths needed to reach the desktop.
        # Adam's provider keys, Python overrides, and unrelated process secrets
        # do not belong in the standalone MCP server's environment.
        env = {
            key: value for key, value in os.environ.items()
            if key in _DESKTOP_ENVIRONMENT_KEYS or key.startswith("LC_")
        }
        configured_env = getattr(self.config, "env", {}) or {}
        env.update({str(key): str(value) for key, value in configured_env.items()})
        return StdioServerParameters(
            command=os.path.expanduser(command),
            # No shell is involved, so expand "~" here ("--project ~/linux-mcp").
            args=[os.path.expanduser(str(arg)) if str(arg).startswith("~") else str(arg) for arg in args],
            cwd=str(cwd.resolve()),
            env=env,
        )

    @staticmethod
    def _field(value: Any, snake_name: str, camel_name: str | None = None, default: Any = None) -> Any:
        camel_name = camel_name or snake_name
        if isinstance(value, dict):
            return value.get(snake_name, value.get(camel_name, default))
        for name in (snake_name, camel_name):
            if hasattr(value, name):
                return getattr(value, name)
        if hasattr(value, "model_dump"):
            dumped = value.model_dump(by_alias=True, mode="json")
            return dumped.get(snake_name, dumped.get(camel_name, default))
        return default

    @classmethod
    def _schema_for_tool(cls, remote_tool: Any) -> dict[str, Any]:
        raw_schema = cls._field(remote_tool, "input_schema", "inputSchema", {})
        if hasattr(raw_schema, "model_dump"):
            raw_schema = raw_schema.model_dump(by_alias=True, mode="json")
        if not isinstance(raw_schema, dict):
            raise ValueError("MCP tool input schema must be a JSON object.")
        schema = copy.deepcopy(raw_schema)
        schema.pop("$schema", None)
        schema.pop("$id", None)
        schema.setdefault("type", "object")
        if schema.get("type") != "object":
            raise ValueError("MCP tool input schema must describe an object.")
        schema.setdefault("properties", {})
        schema.setdefault("required", [])
        schema.setdefault("additionalProperties", False)
        if not isinstance(schema["properties"], dict) or not isinstance(schema["required"], list):
            raise ValueError("MCP tool input schema has invalid properties or required fields.")
        return schema

    @classmethod
    def _canonical_tool(cls, remote_tool: Any) -> tuple[CanonicalTool, str]:
        remote_name = cls._field(remote_tool, "name", default="")
        if not isinstance(remote_name, str) or not _TOOL_NAME_RE.fullmatch(remote_name):
            raise ValueError("MCP server returned an invalid tool name.")
        exposed_name = TOOL_PREFIX + remote_name
        if len(exposed_name) > 64:
            raise ValueError("MCP tool name exceeds the model provider's 64-character limit.")
        description = cls._field(remote_tool, "description", default="")
        description = str(description or f"Linux desktop MCP tool {remote_name}.").strip()
        return CanonicalTool(
            name=exposed_name,
            description=f"Linux desktop MCP. {description}",
            parameters=cls._schema_for_tool(remote_tool),
        ), remote_name

    async def start(self) -> list[CanonicalTool]:
        if not self.enabled:
            return []
        if self.connected:
            return self.get_tools()

        missing_project = self._missing_project_directory()
        if missing_project is not None:
            raise FileNotFoundError(
                f"Linux MCP project directory '{missing_project}' does not exist."
            )

        # The stdio transport uses anyio task groups, which must be entered and
        # exited by the same task. A dedicated owner task keeps that invariant
        # even when a later tool call (in another task) detects a dead server.
        startup_timeout = float(getattr(self.config, "startup_timeout_seconds", 20.0))
        loop = asyncio.get_running_loop()
        ready: asyncio.Future = loop.create_future()
        stop = asyncio.Event()
        owner = asyncio.create_task(self._own_session(ready, stop), name="linux-mcp-session")
        try:
            async with asyncio.timeout(startup_timeout):
                session, initialize_result, listed = await asyncio.shield(ready)

            tools: list[CanonicalTool] = []
            tool_names: dict[str, str] = {}
            for remote_tool in listed.tools:
                canonical, remote_name = self._canonical_tool(remote_tool)
                if canonical.name in tool_names:
                    raise ValueError("MCP server returned duplicate tool names.")
                tools.append(canonical)
                tool_names[canonical.name] = remote_name

            self.raw_instructions = str(self._field(initialize_result, "instructions", default="") or "").strip()
            self.instructions = relevant_server_instructions(
                self.raw_instructions,
                {name.removeprefix(TOOL_PREFIX) for name in tool_names},
            )
            self._tools = tools
            self._tool_names = tool_names
            self._session = session
            self._owner_task = owner
            self._owner_stop = stop
            owner.add_done_callback(self._on_owner_done)
            return self.get_tools()
        except BaseException:
            stop.set()
            await self._finish_owner(owner)
            if ready.done() and not ready.cancelled():
                ready.exception()  # Mark retrieved; the caller already has the error.
            raise

    async def _own_session(self, ready: asyncio.Future, stop: asyncio.Event) -> None:
        """Hold the stdio process and MCP session open until asked to stop."""
        try:
            async with stdio_client(self._server_parameters()) as (read_stream, write_stream):
                async with ClientSession(
                    read_stream, write_stream, elicitation_callback=self._on_elicitation
                ) as session:
                    initialize_result = await session.initialize()
                    listed = await session.list_tools()
                    if not ready.done():
                        ready.set_result((session, initialize_result, listed))
                    await stop.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(
                    exc if isinstance(exc, Exception) else RuntimeError("Linux MCP startup was cancelled.")
                )
            if not isinstance(exc, (Exception, asyncio.CancelledError)):
                raise
        finally:
            if not ready.done():
                ready.set_exception(RuntimeError("Linux MCP session ended before initialization."))

    def _on_owner_done(self, task: asyncio.Task) -> None:
        """Mark the client disconnected when its owner task exits unexpectedly."""
        if task is self._owner_task:
            self._mark_disconnected()

    def _mark_disconnected(self) -> None:
        if self._session is not None:
            print(
                "[Linux MCP] Session lost; Adam will use its built-in desktop tools until it reconnects.",
                flush=True,
            )
        self._session = None
        self._tools = []
        self._tool_names = {}
        self.instructions = ""
        self.raw_instructions = ""
        if self._owner_stop is not None:
            self._owner_stop.set()

    @staticmethod
    async def _finish_owner(owner: asyncio.Task | None, timeout: float = 5.0) -> None:
        if owner is None or owner.done():
            return
        try:
            await asyncio.wait_for(asyncio.shield(owner), timeout=timeout)
        except (asyncio.TimeoutError, Exception):
            owner.cancel()
            try:
                await owner
            except BaseException:
                pass

    def _missing_project_directory(self) -> Path | None:
        """Return a missing `--project` directory so startup fails fast instead of timing out."""
        args = [str(arg) for arg in (getattr(self.config, "args", []) or [])]
        project: str | None = None
        for index, arg in enumerate(args):
            if arg == "--project" and index + 1 < len(args):
                project = args[index + 1]
            elif arg.startswith("--project="):
                project = arg.split("=", 1)[1]
        if not project:
            return None
        configured_cwd = Path(str(getattr(self.config, "cwd", ".") or ".")).expanduser()
        cwd = configured_cwd if configured_cwd.is_absolute() else self.project_root / configured_cwd
        project_path = Path(project).expanduser()
        if not project_path.is_absolute():
            project_path = cwd / project_path
        return None if project_path.is_dir() else project_path

    @staticmethod
    def _confirmation_result(request: LinuxMCPConfirmationRequest) -> LinuxMCPToolResult:
        if request.voice_answerable:
            message = (
                "This action needs the user's confirmation and has not run. "
                f"Confirmation prompt: {request.message}"
            )
        else:
            message = (
                "This action needs typed confirmation (it asks for more than yes or no), "
                "which a voice session cannot provide, so it did not run. "
                f"Confirmation prompt: {request.message}"
            )
        return LinuxMCPToolResult(
            message=message,
            status="confirmation_required",
            dispatched=False,
            confirmation=request,
        )

    def approve_once(self, request: LinuxMCPConfirmationRequest) -> None:
        """Record the user's spoken approval for one exact re-run of ``request``."""
        if not request.voice_answerable:
            raise ValueError("This confirmation needs typed input and cannot be approved by voice.")
        key = (request.exposed_name, _canonical_arguments(request.arguments), request.message)
        self._approvals[key] = time.monotonic() + CONFIRMATION_APPROVAL_TTL_SECONDS

    async def _on_elicitation(self, _context: Any, params: Any):
        """Answer server confirmation prompts.

        A prompt is accepted only when the user already approved this exact tool,
        these exact arguments, and this exact prompt text (one use, short TTL).
        Otherwise it is declined and captured so Adam can ask the user; the
        server then performs no action.
        """
        from mcp import types as mcp_types

        message = str(self._field(params, "message", default="") or "")
        schema = self._field(params, "requested_schema", "requestedSchema", default=None)
        if hasattr(schema, "model_dump"):
            schema = schema.model_dump(by_alias=True, mode="json")
        voice_answerable, boolean_fields = _boolean_only_schema(schema)
        mode = str(self._field(params, "mode", default="form") or "form")
        active = self._active_call
        if active is None or mode != "form":
            return mcp_types.ElicitResult(action="decline")
        exposed_name, arguments = active

        now = time.monotonic()
        self._approvals = {key: expiry for key, expiry in self._approvals.items() if expiry > now}
        key = (exposed_name, _canonical_arguments(arguments), message)
        if voice_answerable and self._approvals.pop(key, None) is not None:
            return mcp_types.ElicitResult(
                action="accept", content={name: True for name in boolean_fields}
            )

        self._captured_confirmation = LinuxMCPConfirmationRequest(
            exposed_name=exposed_name,
            arguments=dict(arguments),
            message=message,
            voice_answerable=voice_answerable,
            boolean_fields=boolean_fields,
        )
        return mcp_types.ElicitResult(action="decline")

    async def call_tool(self, exposed_name: str, arguments: dict[str, Any]) -> LinuxMCPToolResult:
        if not self.connected or self._session is None:
            raise RuntimeError("Linux desktop MCP is not connected.")
        remote_name = self._tool_names.get(exposed_name)
        if remote_name is None:
            raise ValueError("Requested Linux MCP tool is not registered.")
        if not isinstance(arguments, dict):
            raise ValueError("Linux MCP arguments must be an object.")

        timeout = float(getattr(self.config, "call_timeout_seconds", 110.0))
        async with self._call_lock:
            session = self._session
            if session is None:
                raise RuntimeError("Linux desktop MCP is not connected.")
            self._active_call = (exposed_name, dict(arguments))
            self._captured_confirmation = None
            try:
                result = await asyncio.wait_for(
                    session.call_tool(remote_name, arguments),
                    timeout=timeout,
                )
            except MCPError:
                # A declined confirmation may surface as a protocol error; the
                # action did not run, so report it as awaiting the user.
                if self._captured_confirmation is not None:
                    return self._confirmation_result(self._captured_confirmation)
                raise
            except (asyncio.TimeoutError, asyncio.CancelledError):
                # A slow call or an interruption leaves the transport usable.
                raise
            except Exception:
                # Broken pipes / closed streams mean the server process is gone.
                # Stop advertising its tools so Adam's built-ins take over.
                if self._session is session:
                    self._mark_disconnected()
                raise
            finally:
                self._active_call = None
            captured = self._captured_confirmation
            self._captured_confirmation = None
        if captured is not None:
            return self._confirmation_result(captured)

        content = self._field(result, "content", default=[]) or []
        text_parts: list[str] = []
        image: bytes | None = None
        for item in content:
            item_type = self._field(item, "type", default="")
            if item_type == "text":
                text = self._field(item, "text", default="")
                if isinstance(text, str) and text:
                    text_parts.append(text)
            elif item_type == "image" and image is None:
                raw_data = self._field(item, "data", default="")
                try:
                    image = base64.b64decode(raw_data, validate=True) if isinstance(raw_data, str) else bytes(raw_data)
                except (ValueError, TypeError):
                    text_parts.append("Linux MCP returned an invalid image block; screenshot pixels were omitted.")

        structured = self._field(result, "structured_content", "structuredContent")
        if structured is None:
            for text in text_parts:
                try:
                    parsed = json.loads(text)
                except (TypeError, ValueError):
                    continue
                if isinstance(parsed, dict):
                    structured = parsed
                    break
        if hasattr(structured, "model_dump"):
            structured = structured.model_dump(by_alias=True, mode="json")
        if not isinstance(structured, dict):
            structured = None
        if not text_parts and structured is not None:
            text_parts.append(json.dumps(structured, ensure_ascii=False, default=str))
        message = "\n".join(text_parts).strip() or "Linux MCP returned no content."

        is_error = bool(self._field(result, "is_error", "isError", False))
        success = self._field(structured, "success", default=None)
        status = "failed" if is_error or success is False else "ok"
        dispatched = (
            bool(success)
            if remote_name in _MUTATING_TOOLS and success is not None
            else None
        )
        if is_error and not message.startswith("Linux MCP error:"):
            message = f"Linux MCP error: {message}"
        return LinuxMCPToolResult(
            message=message,
            status=status,
            dispatched=dispatched,
            image=image,
            structured_content=structured,
        )

    @staticmethod
    def _context_label(value: Any, limit: int) -> str:
        """Keep compositor-provided labels bounded and on one prompt line."""
        text = " ".join(str(value or "").split())
        return text[:limit].rstrip()

    @classmethod
    def _format_desktop_context(cls, observation: dict[str, Any]) -> str:
        """Format descriptive desktop state without exposing action tokens or IDs."""
        if observation.get("success") is not True:
            return "Unavailable: the desktop observation did not complete successfully."

        lines: list[str] = []
        compositor = cls._context_label(observation.get("compositor"), 80)
        if compositor:
            lines.append(f"Compositor: {json.dumps(compositor, ensure_ascii=False)}")

        windows = observation.get("windows")
        windows = windows if isinstance(windows, list) else []
        normalized_windows = [
            window for window in windows[:100] if isinstance(window, dict)
        ]
        focused = next(
            (window for window in normalized_windows if window.get("is_focused") is True),
            None,
        )

        workspaces = observation.get("workspaces")
        workspaces = workspaces if isinstance(workspaces, list) else []
        normalized_workspaces = [
            workspace for workspace in workspaces[:32] if isinstance(workspace, dict)
        ]
        active_workspace = next(
            (workspace for workspace in normalized_workspaces if workspace.get("is_focused") is True),
            None,
        ) or next(
            (workspace for workspace in normalized_workspaces if workspace.get("is_active") is True),
            None,
        )
        if active_workspace is not None:
            workspace_name = cls._context_label(active_workspace.get("name"), 100)
            if workspace_name:
                lines.append(f"Active workspace: {json.dumps(workspace_name, ensure_ascii=False)}")

        def describe_window(window: dict[str, Any]) -> str:
            app_id = cls._context_label(window.get("app_id"), 100)
            title = cls._context_label(window.get("title"), 180)
            workspace = cls._context_label(window.get("workspace_name"), 80)
            label = " ".join(
                part for part in (
                    json.dumps(app_id, ensure_ascii=False) if app_id else "",
                    json.dumps(title, ensure_ascii=False) if title else "",
                ) if part
            ) or "(unnamed window)"
            if workspace:
                label += f" on workspace {json.dumps(workspace, ensure_ascii=False)}"
            return label

        if focused is not None:
            lines.append(f"Focused window: {describe_window(focused)}")

        other_windows = [window for window in normalized_windows if window is not focused]
        if other_windows:
            lines.append("Other open windows:")
            for window in other_windows[:8]:
                lines.append(f"- {describe_window(window)}")
            if len(other_windows) > 8:
                lines.append(f"- {len(other_windows) - 8} more window(s) omitted")
        elif focused is None:
            lines.append("Open windows: none were reported.")

        if not lines:
            lines.append("No compositor, workspace, or window details were reported.")
        return "\n".join(lines)

    async def get_desktop_context(self) -> str:
        """Observe a compact, read-only desktop summary for ambient prompt context."""
        exposed_name = f"{TOOL_PREFIX}observe_desktop"
        if not self.has_tool(exposed_name):
            return "Unavailable: the Linux MCP desktop observation tool is not exposed."
        result = await self.call_tool(exposed_name, {})
        if result.status != "ok" or result.structured_content is None:
            return "Unavailable: the Linux MCP desktop observation failed."
        return self._format_desktop_context(result.structured_content)

    async def close(self) -> None:
        owner, self._owner_task = self._owner_task, None
        stop, self._owner_stop = self._owner_stop, None
        self._session = None
        self._tools = []
        self._tool_names = {}
        self.instructions = ""
        self.raw_instructions = ""
        if stop is not None:
            stop.set()
        await self._finish_owner(owner)
