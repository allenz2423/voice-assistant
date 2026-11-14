import os
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

import src.tools.filesystem as fs


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    data = tmp_path / "data"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    monkeypatch.setattr(fs.shutil, "which", lambda _name: None)
    return home, data / "Trash"


def test_edit_file_replaces_single_match_and_preserves_mode(tmp_path):
    path = tmp_path / "config.ini"
    path.write_bytes(b"name = old\r\nother = keep\r\n")
    path.chmod(0o640)
    result = fs.edit_file(str(path), "name = old", "name = new")
    assert "replaced 1 occurrence" in result
    assert path.read_bytes() == b"name = new\r\nother = keep\r\n"
    assert (path.stat().st_mode & 0o777) == 0o640


def test_edit_file_requires_unique_match_unless_replace_all(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("a b a b a")
    with pytest.raises(ValueError, match="appears 3 times"):
        fs.edit_file(str(path), "a", "z")
    assert path.read_text() == "a b a b a"
    assert "replaced 3 occurrences" in fs.edit_file(str(path), "a", "z", replace_all=True)
    assert path.read_text() == "z b z b z"


def test_edit_file_errors_when_text_missing_or_empty(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    with pytest.raises(ValueError, match="not found"):
        fs.edit_file(str(path), "absent", "x")
    with pytest.raises(ValueError, match="must not be empty"):
        fs.edit_file(str(path), "", "x")
    with pytest.raises(ValueError):
        fs.edit_file(str(tmp_path / "missing.txt"), "a", "b")


def test_delete_file_uses_xdg_trash_with_trashinfo(isolated_home, tmp_path):
    _home, trash = isolated_home
    target = tmp_path / "work" / "my report.txt"
    target.parent.mkdir()
    target.write_text("draft")

    result = fs.delete_file(str(target))

    assert not target.exists()
    moved = trash / "files" / "my report.txt"
    assert moved.read_text() == "draft"
    assert str(moved) in result
    info = (trash / "info" / "my report.txt.trashinfo").read_text()
    assert info.startswith("[Trash Info]\n")
    path_line = next(line for line in info.splitlines() if line.startswith("Path="))
    assert "%20" in path_line
    assert unquote(path_line[len("Path="):]) == str(target)
    assert "DeletionDate=" in info


def test_delete_file_picks_unique_trash_name(isolated_home, tmp_path):
    _home, trash = isolated_home
    for _ in range(2):
        target = tmp_path / "dup.txt"
        target.write_text("x")
        fs.delete_file(str(target))
    assert (trash / "files" / "dup.txt").exists()
    assert (trash / "files" / "dup.txt.2").exists()
    assert (trash / "info" / "dup.txt.2.trashinfo").exists()


def test_delete_directory_requires_recursive(isolated_home, tmp_path):
    _home, trash = isolated_home
    folder = tmp_path / "folder"
    (folder / "inner").mkdir(parents=True)
    with pytest.raises(IsADirectoryError):
        fs.delete_file(str(folder))
    assert folder.exists()
    fs.delete_file(str(folder), recursive=True)
    assert not folder.exists()
    assert (trash / "files" / "folder" / "inner").is_dir()


def test_delete_symlink_trashes_link_not_target(isolated_home, tmp_path):
    _home, trash = isolated_home
    real = tmp_path / "real.txt"
    real.write_text("keep")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    fs.delete_file(str(link))
    assert real.read_text() == "keep"
    assert (trash / "files" / "link.txt").is_symlink()


@pytest.mark.parametrize("victim", ["/", "/etc/hosts", "/usr/bin", "/var/log", "/boot", "/proc/self"])
def test_delete_refuses_system_paths(isolated_home, victim):
    with pytest.raises(PermissionError):
        fs.delete_file(victim, recursive=True)


def test_delete_refuses_home_and_its_parents(isolated_home):
    home, _trash = isolated_home
    with pytest.raises(PermissionError):
        fs.delete_file(str(home), recursive=True)
    with pytest.raises(PermissionError):
        fs.delete_file("~", recursive=True)
    with pytest.raises(PermissionError):
        fs.delete_file(str(home.parent), recursive=True)


def test_delete_missing_file_raises(isolated_home, tmp_path):
    with pytest.raises(FileNotFoundError):
        fs.delete_file(str(tmp_path / "nope.txt"))


def test_delete_prefers_gio_trash(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    target = tmp_path / "file.txt"
    target.write_text("x")
    monkeypatch.setattr(fs.shutil, "which", lambda name: "/usr/bin/gio" if name == "gio" else None)
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(fs.subprocess, "run", fake_run)
    result = fs.delete_file(str(target))
    assert calls == [["/usr/bin/gio", "trash", "--", str(target)]]
    assert "to the trash" in result
