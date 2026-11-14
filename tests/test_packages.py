import subprocess

import pytest

import src.tools.packages as packages

ARCH_RELEASE = 'NAME="CachyOS Linux"\nID=cachyos\nID_LIKE=arch\n'

PACMAN_SS = """cachyos-extra-v3/htop 3.5.3-1.1
    Interactive process viewer
extra/htop 3.5.3-1 [installed]
    Interactive process viewer
extra/btop 1.4.0-1
    A monitor of resources
"""

AUR_SS = """aur/htop-git 1:3.3.0.r64.gef6658c2-1 [+38 ~0.00]
    Interactive text-mode process viewer
"""

FLATPAK_SEARCH = (
    "org.videolan.VLC\tVLC\tVLC media player\n"
    "com.spotify.Client\tSpotify\tOnline music streaming service\n"
)


class FakeHost:
    def __init__(self, monkeypatch, tmp_path, release=ARCH_RELEASE, binaries=None):
        os_release = tmp_path / "os-release"
        os_release.write_text(release)
        monkeypatch.setattr(packages, "OS_RELEASE", os_release)
        self.binaries = set(
            binaries
            if binaries is not None
            else {"pacman", "paru", "yay", "flatpak", "pkexec", "checkupdates", "apt-get"}
        )
        monkeypatch.setattr(
            packages.shutil, "which", lambda name: f"/usr/bin/{name}" if name in self.binaries else None
        )
        self.calls = []
        self.responses = {}
        self.timeouts = []
        monkeypatch.setattr(packages.subprocess, "run", self.run)

    def on(self, prefix, code=0, out="", err=""):
        self.responses[tuple(prefix)] = (code, out, err)

    def run(self, argv, **kwargs):
        assert isinstance(argv, list), "argv lists only"
        assert "shell" not in kwargs
        self.calls.append(argv)
        self.timeouts.append(kwargs.get("timeout"))
        best = None
        for prefix, response in self.responses.items():
            if tuple(argv[: len(prefix)]) == prefix and (best is None or len(prefix) > len(best[0])):
                best = (prefix, response)
        code, out, err = best[1] if best else (1, "", "unexpected command")
        return subprocess.CompletedProcess(argv, code, out, err)


@pytest.fixture
def host(monkeypatch, tmp_path):
    return FakeHost(monkeypatch, tmp_path)


def test_detects_arch_even_with_apt_binary(host):
    assert packages.detect_native_manager() == "pacman"


def test_detects_debian(monkeypatch, tmp_path):
    FakeHost(monkeypatch, tmp_path, release="ID=ubuntu\nID_LIKE=debian\n", binaries={"apt-get", "pacman"})
    assert packages.detect_native_manager() == "apt-get"


def test_search_labels_sources_and_dedupes(host):
    host.on(["pacman", "-Ss"], out=PACMAN_SS)
    host.on(["flatpak", "search"], out=FLATPAK_SEARCH)
    host.on(["paru", "-Ss", "--aur"], out=AUR_SS)
    result = packages.search_packages("htop")
    assert "pacman repositories:" in result
    assert result.count("- htop 3.5.3") == 1
    assert "Flatpak (Flathub):" in result and "[org.videolan.VLC]" in result
    assert "AUR (needs a terminal to install):" in result and "htop-git" in result
    assert ["pacman", "-Ss", "--", "htop"] in host.calls
    assert all(t == packages.SEARCH_TIMEOUT for t in host.timeouts)


def test_search_respects_limit_and_reports_nothing(host):
    host.on(["pacman", "-Ss"], out=PACMAN_SS)
    result = packages.search_packages("top", limit=1)
    assert "btop" not in result
    host.responses.clear()
    assert packages.search_packages("zzz") == "No packages found for 'zzz'."


def test_install_native_uses_pkexec_pacman(host):
    host.on(["pacman", "-Si"], out="Name : htop\n")
    host.on(["pkexec", "pacman"], out="done")
    result = packages.install_packages(["htop", "btop"])
    assert ["pkexec", "pacman", "-S", "--needed", "--noconfirm", "--", "htop", "btop"] in host.calls
    assert result == "Installed htop, btop with pacman."
    assert host.timeouts[-1] == 30 * 60


def test_install_auto_falls_back_to_flatpak(host):
    host.on(["pacman", "-Si"], code=1, err="error: package 'spotify' was not found")
    host.on(["flatpak", "search"], out=FLATPAK_SEARCH)
    host.on(["flatpak", "install"], out="Installing")
    result = packages.install_packages(["spotify"])
    assert ["flatpak", "install", "--user", "-y", "flathub", "com.spotify.Client"] in host.calls
    assert "com.spotify.Client from Flathub" in result
    assert not any(call[0] == "pkexec" for call in host.calls)


def test_install_aur_only_returns_terminal_command(host):
    host.on(["pacman", "-Si"], code=1)
    host.on(["flatpak", "search"], out="")
    host.on(["paru", "-Si", "--aur"], out="Repository : aur\nName : visual-studio-code-bin\n")
    result = packages.install_packages(["visual-studio-code-bin"])
    assert "paru -S visual-studio-code-bin" in result and "terminal" in result
    assert not any(call[0] in ("pkexec", "paru") and "-S" == call[1] for call in host.calls)


def test_install_flatpak_id_directly(host):
    host.on(["flatpak", "install"])
    packages.install_packages(["org.videolan.VLC"])
    assert host.calls == [["flatpak", "install", "--user", "-y", "flathub", "org.videolan.VLC"]]


def test_install_reports_cancelled_auth_and_last_error(host):
    host.on(["pacman", "-Si"], out="Name : htop\n")
    host.on(["pkexec"], code=126)
    assert "authorization was not granted" in packages.install_packages(["htop"])
    host.on(["pkexec"], code=1, err="resolving dependencies...\nerror: failed to commit transaction (conflicting files)\n")
    assert packages.install_packages(["htop"]).endswith("error: failed to commit transaction (conflicting files)")


@pytest.mark.parametrize(
    "names",
    [["bad name"], ["rm;ls"], ["-Rns"], ["$(reboot)"], [], ["x" * 101], [f"p{i}" for i in range(21)]],
)
def test_install_validates_names(host, names):
    result = packages.install_packages(names)
    assert host.calls == []
    assert result


def test_install_unknown_package(host):
    host.on(["pacman", "-Si"], code=1)
    host.on(["flatpak", "search"], out="")
    host.on(["paru", "-Si"], code=1)
    assert "couldn't find nothere" in packages.install_packages(["nothere"])


def test_remove_native_and_flatpak(host):
    host.on(["flatpak", "list"], out="com.spotify.Client\tSpotify\t1.2\n")
    host.on(["pkexec", "pacman"])
    host.on(["flatpak", "uninstall"])
    result = packages.remove_packages(["htop", "com.spotify.Client"])
    assert ["pkexec", "pacman", "-Rns", "--noconfirm", "--", "htop"] in host.calls
    assert ["flatpak", "uninstall", "-y", "--noninteractive", "com.spotify.Client"] in host.calls
    assert result == "Removed htop. Removed com.spotify.Client."


def test_list_installed_filters(host):
    host.on(["pacman", "-Q"], out="htop 3.5.3-1\nbtop 1.4.0-1\nfirefox 140-1\n")
    host.on(["flatpak", "list"], out="com.spotify.Client\tSpotify\t1.2\n")
    assert packages.list_installed_packages() == (
        "Installed: 3 pacman packages and 1 Flatpak apps. Flatpak apps: Spotify."
    )
    result = packages.list_installed_packages("top")
    assert "- htop 3.5.3-1" in result and "- btop 1.4.0-1" in result and "firefox" not in result
    assert "Spotify [com.spotify.Client] 1.2 (Flatpak)" in packages.list_installed_packages("spot")
    assert "Nothing installed" in packages.list_installed_packages("zzz")


def test_update_check_lists_pending(host):
    host.on(["checkupdates"], out="linux 6.18.1-1 -> 6.18.2-1\nmesa 25.0-1 -> 25.1-1\n")
    host.on(["flatpak", "remote-ls"], out="org.videolan.VLC\n")
    result = packages.update_system()
    assert result == "2 system updates: linux, mesa. 1 Flatpak update: org.videolan.VLC."
    assert not any(call[0] == "pkexec" for call in host.calls)


def test_update_check_none_pending_and_pacman_fallback(host):
    host.binaries.discard("checkupdates")
    host.on(["pacman", "-Qu"], code=1)
    host.on(["flatpak", "remote-ls"], out="")
    assert packages.update_system() == "System packages are up to date. Flatpak apps are up to date."


def test_update_apply(host):
    host.on(["pkexec", "pacman", "-Syu"])
    host.on(["flatpak", "update"])
    result = packages.update_system(apply=True)
    assert host.calls == [["pkexec", "pacman", "-Syu", "--noconfirm"], ["flatpak", "update", "-y", "--user"]]
    assert result == "System packages are updated. Flatpak apps are updated."
    assert host.timeouts == [30 * 60, 30 * 60]


def test_update_apply_failure_reports_last_line(host):
    host.on(["pkexec", "pacman", "-Syu"], code=1, err=":: Synchronizing\nerror: failed retrieving file\n")
    host.on(["flatpak", "update"])
    assert "The system update failed: error: failed retrieving file" in packages.update_system(apply=True)


def test_dnf_install(monkeypatch, tmp_path):
    host = FakeHost(monkeypatch, tmp_path, release="ID=fedora\n", binaries={"dnf", "pkexec"})
    host.on(["dnf", "info"], out="Name : htop\n")
    host.on(["pkexec", "dnf"])
    assert packages.install_packages(["htop"]) == "Installed htop with dnf."
    assert ["pkexec", "dnf", "install", "-y", "--", "htop"] in host.calls
