"""Search, install, remove, and update software through the host's package managers.

Supports the distribution's native manager (pacman on Arch-likes, dnf, apt-get,
zypper), Flatpak (per-user installs from Flathub), and read-only AUR search via
paru or yay. Privileged changes go through ``pkexec`` so the user approves them
in a graphical polkit prompt. AUR packages are never built here; Adam returns
the exact helper command for the user to run in a terminal.

Every function is synchronous and returns a short, speakable string; callers
run them through ``asyncio.to_thread``. Commands are argv lists only.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

SEARCH_TIMEOUT = 30
QUERY_TIMEOUT = 30
CHANGE_TIMEOUT = 30 * 60
MAX_NAMES = 20
NAME_PATTERN = re.compile(r"^[A-Za-z0-9@._+-]{1,100}$")
FLATPAK_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*(\.[A-Za-z0-9_-]+){2,}$")
OS_RELEASE = Path("/etc/os-release")

_DISTRO_MANAGERS = (
    ({"arch", "archlinux", "cachyos", "manjaro", "endeavouros", "garuda", "artix"}, "pacman"),
    ({"fedora", "rhel", "centos", "rocky", "almalinux", "nobara"}, "dnf"),
    ({"opensuse", "suse", "opensuse-tumbleweed", "opensuse-leap", "sles"}, "zypper"),
    ({"debian", "ubuntu", "linuxmint", "pop", "elementary", "raspbian", "kali"}, "apt-get"),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run(argv: list[str], timeout: float) -> tuple[int, str, str]:
    """Run argv without a shell; return (returncode, stdout, stderr)."""
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    try:
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
            env=env,
        )
    except FileNotFoundError:
        return 127, "", f"{argv[0]} is not installed"
    except subprocess.TimeoutExpired:
        return 124, "", f"{argv[0]} timed out after {int(timeout)} seconds"
    except OSError as exc:
        return 1, "", str(exc)
    return result.returncode, result.stdout or "", result.stderr or ""


def _last_error_line(stdout: str, stderr: str) -> str:
    for text in (stderr, stdout):
        lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
        if lines:
            return lines[-1][:240]
    return "no error output"


def _failure(action: str, code: int, stdout: str, stderr: str, privileged: bool = False) -> str:
    if privileged and code in (126, 127):
        # pkexec: 126 = authentication dialog dismissed, 127 = not authorised.
        return f"{action} was cancelled: authorization was not granted."
    return f"{action} failed: {_last_error_line(stdout, stderr)}"


def _read_os_release() -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        text = OS_RELEASE.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return values
    for line in text.splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def detect_native_manager() -> str | None:
    """Return the distro's native manager name, preferring /etc/os-release over binaries."""
    release = _read_os_release()
    ids = {release.get("ID", "").lower()} | set(release.get("ID_LIKE", "").lower().split())
    ids.discard("")
    for distro_ids, manager in _DISTRO_MANAGERS:
        if ids & distro_ids and shutil.which(manager):
            return manager
    if ids:
        # A known distro whose manager is missing, or an unknown distro: fall back
        # to whatever exists, but never pick apt on an Arch-like system.
        arch_like = bool(ids & _DISTRO_MANAGERS[0][0])
        for manager in ("pacman", "dnf", "zypper", "apt-get"):
            if arch_like and manager == "apt-get":
                continue
            if shutil.which(manager):
                return manager
        return None
    for manager in ("pacman", "dnf", "zypper", "apt-get"):
        if shutil.which(manager):
            return manager
    return None


def _aur_helper() -> str | None:
    for helper in ("paru", "yay"):
        if shutil.which(helper):
            return helper
    return None


def _has_flatpak() -> bool:
    return shutil.which("flatpak") is not None


def _looks_like_flatpak_id(name: str) -> bool:
    return bool(FLATPAK_ID_PATTERN.match(name))


def _validate_names(names) -> tuple[list[str], str | None]:
    if isinstance(names, str):
        names = names.replace(",", " ").split()
    cleaned: list[str] = []
    for raw in names or []:
        name = str(raw).strip()
        if not name:
            continue
        if not NAME_PATTERN.match(name) or name.startswith("-"):
            return [], f"'{name[:60]}' is not a valid package name."
        if name not in cleaned:
            cleaned.append(name)
    if not cleaned:
        return [], "Please name at least one package."
    if len(cleaned) > MAX_NAMES:
        return [], f"That's {len(cleaned)} packages; I handle at most {MAX_NAMES} at a time."
    return cleaned, None


def _clamp_limit(limit) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = 10
    return min(max(value, 1), 50)


def _join_names(items: list[str], limit: int = 15) -> str:
    if len(items) <= limit:
        return ", ".join(items)
    return ", ".join(items[:limit]) + f", and {len(items) - limit} more"


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def _parse_pacman_style_search(text: str) -> list[tuple[str, str, str, str]]:
    """Parse pacman/paru/yay -Ss output into (repo, name, version, description)."""
    results: list[tuple[str, str, str, str]] = []
    current: list[str] | None = None
    for line in text.splitlines():
        if not line.strip():
            continue
        if not line[:1].isspace():
            match = re.match(r"^(\S+)/(\S+)\s+(\S+)", line)
            if match:
                current = [match.group(1), match.group(2), match.group(3), ""]
                results.append(current)  # type: ignore[arg-type]
            else:
                current = None
        elif current is not None and not current[3]:
            current[3] = line.strip()
    return [tuple(item) for item in results]  # type: ignore[misc]


def _search_native(manager: str, query: str, limit: int) -> list[str]:
    if manager == "pacman":
        code, out, _ = _run(["pacman", "-Ss", "--", query], SEARCH_TIMEOUT)
        if code != 0:
            return []
        seen: set[str] = set()
        lines: list[str] = []
        for repo, name, version, desc in _parse_pacman_style_search(out):
            if name in seen:
                continue
            seen.add(name)
            lines.append(f"{name} {version} ({repo}){': ' + desc if desc else ''}")
        return lines[:limit]
    if manager == "apt-get":
        code, out, _ = _run(["apt-cache", "search", "--", query], SEARCH_TIMEOUT)
        if code != 0:
            return []
        lines = []
        for line in out.splitlines():
            name, sep, desc = line.partition(" - ")
            if name.strip():
                lines.append(f"{name.strip()}{': ' + desc.strip() if sep else ''}")
        return lines[:limit]
    if manager == "dnf":
        code, out, _ = _run(["dnf", "search", "-q", "--", query], SEARCH_TIMEOUT)
        if code != 0:
            return []
        lines = []
        for line in out.splitlines():
            if line.startswith(("=", " ")) or " : " not in line:
                continue
            name, _, desc = line.partition(" : ")
            lines.append(f"{name.strip()}: {desc.strip()}")
        return lines[:limit]
    if manager == "zypper":
        code, out, _ = _run(["zypper", "--non-interactive", "search", "--", query], SEARCH_TIMEOUT)
        if code != 0:
            return []
        lines = []
        for line in out.splitlines():
            cells = [cell.strip() for cell in line.split("|")]
            if len(cells) >= 4 and cells[1] and cells[1] != "Name" and not set(cells[1]) <= {"-", "+"}:
                lines.append(f"{cells[1]}: {cells[3]}" if cells[3] else cells[1])
        return lines[:limit]
    return []


def _search_flatpak(query: str, limit: int) -> list[tuple[str, str, str]]:
    """Return (application id, name, description) from Flatpak remotes."""
    code, out, _ = _run(
        ["flatpak", "search", "--columns=application,name,description", "--", query], SEARCH_TIMEOUT
    )
    if code != 0:
        return []
    results = []
    for line in out.splitlines():
        cells = line.split("\t")
        if len(cells) < 2 or not cells[0].strip() or "\x1b" in cells[0]:
            continue
        app_id = cells[0].strip()
        if not _looks_like_flatpak_id(app_id):
            continue
        results.append((app_id, cells[1].strip(), cells[2].strip() if len(cells) > 2 else ""))
    return results[:limit]


def _search_aur(helper: str, query: str, limit: int) -> list[str]:
    code, out, _ = _run([helper, "-Ss", "--aur", "--", query], SEARCH_TIMEOUT)
    if code != 0:
        return []
    lines = []
    for _repo, name, version, desc in _parse_pacman_style_search(out):
        lines.append(f"{name} {version}{': ' + desc if desc else ''}")
    return lines[:limit]


def search_packages(query: str, limit: int = 10) -> str:
    """Search native repositories, Flatpak (Flathub), and the AUR when available."""
    text = str(query or "").strip()
    if not text:
        return "Please tell me what software to search for."
    if len(text) > 100 or text.startswith("-"):
        return "That search term isn't valid."
    limit = _clamp_limit(limit)
    sections: list[str] = []
    manager = detect_native_manager()
    if manager:
        native = _search_native(manager, text, limit)
        if native:
            sections.append(f"{manager} repositories:\n" + "\n".join(f"- {line}" for line in native))
    if _has_flatpak():
        flat = _search_flatpak(text, limit)
        if flat:
            sections.append(
                "Flatpak (Flathub):\n"
                + "\n".join(f"- {name} [{app_id}]{': ' + desc if desc else ''}" for app_id, name, desc in flat)
            )
    if manager == "pacman":
        helper = _aur_helper()
        if helper:
            aur = _search_aur(helper, text, limit)
            if aur:
                sections.append(
                    "AUR (needs a terminal to install):\n" + "\n".join(f"- {line}" for line in aur)
                )
    if not sections:
        return f"No packages found for '{text}'."
    return f"Package search results for '{text}':\n" + "\n".join(sections)


# ---------------------------------------------------------------------------
# Installed packages
# ---------------------------------------------------------------------------


def _installed_native(manager: str) -> list[tuple[str, str]] | None:
    if manager == "pacman":
        argv = ["pacman", "-Q"]
    elif manager == "apt-get":
        argv = ["dpkg-query", "-W", "-f=${Package} ${Version}\n"]
    elif manager in ("dnf", "zypper"):
        argv = ["rpm", "-qa", "--qf", "%{NAME} %{VERSION}-%{RELEASE}\n"]
    else:
        return None
    code, out, _ = _run(argv, QUERY_TIMEOUT)
    if code != 0:
        return None
    packages = []
    for line in out.splitlines():
        parts = line.split()
        if parts:
            packages.append((parts[0], parts[1] if len(parts) > 1 else ""))
    return packages


def _installed_flatpaks() -> list[tuple[str, str, str]] | None:
    code, out, _ = _run(["flatpak", "list", "--app", "--columns=application,name,version"], QUERY_TIMEOUT)
    if code != 0:
        return None
    apps = []
    for line in out.splitlines():
        cells = line.split("\t")
        if cells and cells[0].strip():
            apps.append(
                (cells[0].strip(), cells[1].strip() if len(cells) > 1 else "", cells[2].strip() if len(cells) > 2 else "")
            )
    return apps


def list_installed_packages(query: str = "") -> str:
    """List installed native packages and Flatpak apps, optionally filtered by a substring."""
    needle = str(query or "").strip().lower()
    manager = detect_native_manager()
    native = _installed_native(manager) if manager else None
    flatpaks = _installed_flatpaks() if _has_flatpak() else None
    if native is None and flatpaks is None:
        return "I couldn't read the installed package list."
    if not needle:
        parts = []
        if native is not None:
            parts.append(f"{len(native)} {manager} packages")
        if flatpaks is not None:
            parts.append(f"{len(flatpaks)} Flatpak apps")
        summary = "Installed: " + " and ".join(parts) + "."
        if flatpaks:
            summary += " Flatpak apps: " + _join_names([name or app_id for app_id, name, _ in flatpaks], 20) + "."
        return summary
    native_hits = [f"{name} {version}".strip() for name, version in (native or []) if needle in name.lower()]
    flat_hits = [
        f"{name or app_id} [{app_id}] {version}".strip()
        for app_id, name, version in (flatpaks or [])
        if needle in app_id.lower() or needle in name.lower()
    ]
    if not native_hits and not flat_hits:
        return f"Nothing installed matches '{query}'."
    lines = [f"Installed packages matching '{query}':"]
    lines += [f"- {item}" for item in native_hits[:30]]
    if len(native_hits) > 30:
        lines.append(f"- and {len(native_hits) - 30} more native packages")
    lines += [f"- {item} (Flatpak)" for item in flat_hits[:30]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Install / remove
# ---------------------------------------------------------------------------


def _native_has(manager: str, name: str) -> bool:
    if manager == "pacman":
        argv = ["pacman", "-Si", "--", name]
    elif manager == "apt-get":
        argv = ["apt-cache", "show", "--", name]
    elif manager == "dnf":
        argv = ["dnf", "info", "-q", "--", name]
    elif manager == "zypper":
        argv = ["zypper", "--non-interactive", "info", "--", name]
    else:
        return False
    code, out, _ = _run(argv, QUERY_TIMEOUT)
    if code != 0 or not out.strip():
        return False
    if manager == "zypper" and "not found" in out.lower():
        return False
    return True


def _aur_has(helper: str, name: str) -> bool:
    code, out, _ = _run([helper, "-Si", "--aur", "--", name], QUERY_TIMEOUT)
    return code == 0 and bool(out.strip())


def _flatpak_match(name: str) -> str | None:
    """Find a Flathub app whose id or display name matches ``name`` exactly."""
    lowered = name.lower()
    for app_id, display, _ in _search_flatpak(name, 50):
        if app_id.lower() == lowered or display.lower() == lowered or app_id.lower().endswith("." + lowered):
            return app_id
    return None


def _native_install_argv(manager: str, names: list[str]) -> list[str]:
    return {
        "pacman": ["pkexec", "pacman", "-S", "--needed", "--noconfirm", "--"],
        "apt-get": ["pkexec", "apt-get", "install", "-y", "--"],
        "dnf": ["pkexec", "dnf", "install", "-y", "--"],
        "zypper": ["pkexec", "zypper", "--non-interactive", "install", "--"],
    }[manager] + names


def _native_remove_argv(manager: str, names: list[str]) -> list[str]:
    return {
        "pacman": ["pkexec", "pacman", "-Rns", "--noconfirm", "--"],
        "apt-get": ["pkexec", "apt-get", "remove", "-y", "--"],
        "dnf": ["pkexec", "dnf", "remove", "-y", "--"],
        "zypper": ["pkexec", "zypper", "--non-interactive", "remove", "--"],
    }[manager] + names


def install_packages(names: list[str], source: str = "auto") -> str:
    """Install packages. source: auto | native | flatpak | aur (AUR returns a terminal command)."""
    cleaned, error = _validate_names(names)
    if error:
        return error
    source = str(source or "auto").strip().lower()
    if source not in {"auto", "native", "flatpak", "aur"}:
        return "Source must be auto, native, flatpak, or aur."
    manager = detect_native_manager()
    helper = _aur_helper() if manager == "pacman" else None

    native: list[str] = []
    flatpak: list[str] = []
    aur: list[str] = []
    missing: list[str] = []
    for name in cleaned:
        if source == "native":
            native.append(name)
        elif source == "flatpak":
            flatpak.append(name if _looks_like_flatpak_id(name) else (_flatpak_match(name) or name))
        elif source == "aur":
            aur.append(name)
        elif _looks_like_flatpak_id(name) and _has_flatpak():
            flatpak.append(name)
        elif manager and _native_has(manager, name):
            native.append(name)
        elif _has_flatpak() and (app_id := _flatpak_match(name)):
            flatpak.append(app_id)
        elif helper and _aur_has(helper, name):
            aur.append(name)
        else:
            missing.append(name)

    messages: list[str] = []
    if native:
        if not manager:
            messages.append("I couldn't find a native package manager.")
        elif not shutil.which("pkexec"):
            messages.append("pkexec is not installed, so I can't request administrator rights.")
        else:
            code, out, err = _run(_native_install_argv(manager, native), CHANGE_TIMEOUT)
            if code == 0:
                messages.append(f"Installed {_join_names(native)} with {manager}.")
            else:
                messages.append(_failure(f"Installing {_join_names(native)}", code, out, err, privileged=True))
    for app_id in flatpak:
        if not _has_flatpak():
            messages.append("Flatpak is not installed.")
            break
        code, out, err = _run(["flatpak", "install", "--user", "-y", "flathub", app_id], CHANGE_TIMEOUT)
        if code == 0:
            messages.append(f"Installed {app_id} from Flathub.")
        else:
            messages.append(_failure(f"Installing {app_id} from Flathub", code, out, err))
    if aur:
        tool = helper or "paru"
        messages.append(
            f"{_join_names(aur)} {'is' if len(aur) == 1 else 'are'} in the AUR, which I don't build automatically. "
            f"Run this in a terminal: {tool} -S {' '.join(aur)}"
        )
    if missing:
        messages.append(f"I couldn't find {_join_names(missing)} in any repository.")
    return " ".join(messages)


def _installed_flatpak_ids() -> set[str]:
    apps = _installed_flatpaks() or []
    return {app_id for app_id, _, _ in apps}


def remove_packages(names: list[str]) -> str:
    """Remove native packages (with unneeded dependencies) and Flatpak apps."""
    cleaned, error = _validate_names(names)
    if error:
        return error
    manager = detect_native_manager()
    flatpak_ids = _installed_flatpak_ids() if _has_flatpak() else set()
    flatpak = [name for name in cleaned if name in flatpak_ids or _looks_like_flatpak_id(name)]
    native = [name for name in cleaned if name not in flatpak]
    messages: list[str] = []
    if native:
        if not manager:
            messages.append("I couldn't find a native package manager.")
        elif not shutil.which("pkexec"):
            messages.append("pkexec is not installed, so I can't request administrator rights.")
        else:
            code, out, err = _run(_native_remove_argv(manager, native), CHANGE_TIMEOUT)
            if code == 0:
                messages.append(f"Removed {_join_names(native)}.")
            else:
                messages.append(_failure(f"Removing {_join_names(native)}", code, out, err, privileged=True))
    for app_id in flatpak:
        if not _has_flatpak():
            messages.append("Flatpak is not installed.")
            break
        code, out, err = _run(["flatpak", "uninstall", "-y", "--noninteractive", app_id], CHANGE_TIMEOUT)
        if code == 0:
            messages.append(f"Removed {app_id}.")
        else:
            messages.append(_failure(f"Removing {app_id}", code, out, err))
    return " ".join(messages)


# ---------------------------------------------------------------------------
# Updates
# ---------------------------------------------------------------------------


def _pending_native(manager: str) -> tuple[list[str] | None, str]:
    """Return (package names with updates, error) for the native manager."""
    if manager == "pacman":
        if shutil.which("checkupdates"):
            code, out, err = _run(["checkupdates"], SEARCH_TIMEOUT * 4)
            if code == 2:  # checkupdates: no updates available
                return [], ""
        else:
            code, out, err = _run(["pacman", "-Qu"], SEARCH_TIMEOUT)
            if code == 1 and not out.strip():
                return [], ""
        if code != 0:
            return None, _last_error_line(out, err)
        return [line.split()[0] for line in out.splitlines() if line.strip()], ""
    if manager == "apt-get":
        code, out, err = _run(["apt-get", "-s", "upgrade"], SEARCH_TIMEOUT * 4)
        if code != 0:
            return None, _last_error_line(out, err)
        return [line.split()[1] for line in out.splitlines() if line.startswith("Inst ")], ""
    if manager == "dnf":
        code, out, err = _run(["dnf", "check-update", "-q"], SEARCH_TIMEOUT * 4)
        if code == 0:
            return [], ""
        if code != 100:
            return None, _last_error_line(out, err)
        names = []
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 3 and not line.startswith(" "):
                names.append(parts[0].rsplit(".", 1)[0])
        return names, ""
    if manager == "zypper":
        code, out, err = _run(["zypper", "--non-interactive", "list-updates"], SEARCH_TIMEOUT * 4)
        if code != 0:
            return None, _last_error_line(out, err)
        names = []
        for line in out.splitlines():
            cells = [cell.strip() for cell in line.split("|")]
            if len(cells) >= 5 and cells[0] == "v":
                names.append(cells[2])
        return names, ""
    return None, "unsupported package manager"


def _pending_flatpak() -> list[str] | None:
    code, out, _ = _run(["flatpak", "remote-ls", "--updates", "--columns=application"], SEARCH_TIMEOUT * 2)
    if code != 0:
        return None
    return [line.strip() for line in out.splitlines() if line.strip()]


def _native_upgrade_argvs(manager: str) -> list[list[str]]:
    return {
        "pacman": [["pkexec", "pacman", "-Syu", "--noconfirm"]],
        "apt-get": [["pkexec", "apt-get", "update"], ["pkexec", "apt-get", "upgrade", "-y"]],
        "dnf": [["pkexec", "dnf", "upgrade", "-y"]],
        "zypper": [["pkexec", "zypper", "--non-interactive", "update"]],
    }[manager]


def update_system(apply: bool = False) -> str:
    """List available updates, or with apply=True install them (native via pkexec, then Flatpak)."""
    manager = detect_native_manager()
    has_flatpak = _has_flatpak()
    if not manager and not has_flatpak:
        return "I couldn't find a supported package manager."
    if not apply:
        parts: list[str] = []
        if manager:
            pending, error = _pending_native(manager)
            if pending is None:
                parts.append(f"I couldn't check {manager} updates: {error}.")
            elif pending:
                parts.append(f"{len(pending)} system update{'s' if len(pending) != 1 else ''}: {_join_names(pending)}.")
            else:
                parts.append("System packages are up to date.")
        if has_flatpak:
            flat = _pending_flatpak()
            if flat is None:
                parts.append("I couldn't check Flatpak updates.")
            elif flat:
                parts.append(f"{len(flat)} Flatpak update{'s' if len(flat) != 1 else ''}: {_join_names(flat)}.")
            else:
                parts.append("Flatpak apps are up to date.")
        return " ".join(parts)

    messages: list[str] = []
    if manager:
        if not shutil.which("pkexec"):
            messages.append("pkexec is not installed, so I can't update system packages.")
        else:
            for argv in _native_upgrade_argvs(manager):
                code, out, err = _run(argv, CHANGE_TIMEOUT)
                if code != 0:
                    messages.append(_failure("The system update", code, out, err, privileged=True))
                    break
            else:
                messages.append("System packages are updated.")
    if has_flatpak:
        code, out, err = _run(["flatpak", "update", "-y", "--user"], CHANGE_TIMEOUT)
        if code == 0:
            messages.append("Flatpak apps are updated.")
        else:
            messages.append(_failure("The Flatpak update", code, out, err))
    return " ".join(messages)
