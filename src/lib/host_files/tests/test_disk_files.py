"""Tests of creating, overwriting and naming files on disk inside the mounts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import resource
import stat
import threading

import pytest

from lib.foundation.naming import segment
from lib.foundation.text_merge import TextMergeConflict
from lib.host_files.disk_files import DiskFiles
from tests.support.file_roots import mounted_roots
from tests.support.scope import RecordingScope


@pytest.fixture
def vault(tmp_path):
    directory = tmp_path / "vault"
    directory.mkdir()
    return directory


def test_creating_is_exclusive_and_records_one_change_keyed_by_the_resolved_path(vault):
    scope = RecordingScope()
    files = DiskFiles(mounted_roots(vault), scope)

    created = files.create(vault / "sub" / ".." / "a.tex", "one")
    with pytest.raises(FileExistsError):
        files.create(vault / "a.tex", "two")
    image = files.create(vault / "a.png", b"\x89PNG")

    assert created == vault.resolve() / "a.tex"
    assert created.read_text() == "one"
    assert image.read_bytes() == b"\x89PNG"
    assert scope.changes == [
        {"kind": "document", "key": str(created), "operation": "write"},
        {"kind": "document", "key": str(image), "operation": "write"},
    ]


@contextmanager
def full_disk(free_bytes: int):
    """Let every file write of this process fail once the file holds *free_bytes*."""
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (free_bytes, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


def test_a_write_that_fails_halfway_leaves_the_old_file_whole_and_records_nothing(vault):
    scope = RecordingScope()
    note = vault / "note.md"
    note.write_text("old")

    with full_disk(free_bytes=1024), pytest.raises(OSError, match="File too large"):
        DiskFiles(mounted_roots(vault), scope).write(str(note), "new" * 100_000)

    assert note.read_text() == "old"
    assert [path.name for path in vault.iterdir()] == ["note.md"]
    assert scope.changes == []


def test_a_write_keeps_the_mode_and_a_symlink(vault):
    script = vault / "script.sh"
    script.write_text("old")
    script.chmod(0o750)
    link = vault / "link.sh"
    link.symlink_to(script)

    DiskFiles(mounted_roots(vault), RecordingScope()).write(str(link), "new")

    assert link.is_symlink() and link.resolve() == script
    assert script.read_text() == "new"
    assert stat.S_IMODE(script.stat().st_mode) == 0o750


@pytest.mark.parametrize("name", ["board.canvas", "analysis.ipynb", "Board.CANVAS"])
def test_a_canvas_or_notebook_changed_since_its_base_is_refused_even_when_the_changes_are_apart(vault, name):
    scope = RecordingScope()
    file = vault / name
    file.write_text("a\nb\nc\nd changed\n")

    with pytest.raises(TextMergeConflict):
        DiskFiles(mounted_roots(vault), scope).write_over(str(file), "a changed\nb\nc\nd\n", "a\nb\nc\nd\n")

    assert file.read_text() == "a\nb\nc\nd changed\n"
    assert scope.changes == []


def test_a_text_file_changed_apart_since_its_base_is_merged(vault):
    note = vault / "note.md"
    note.write_text("a\nb\nc\nd changed\n")

    stored = DiskFiles(mounted_roots(vault), RecordingScope()).write_over(str(note), "a changed\nb\nc\nd\n", "a\nb\nc\nd\n")

    assert stored == note.read_text() == "a changed\nb\nc\nd changed\n"


def test_two_saves_of_a_file_and_its_symlink_at_once_are_merged(vault, monkeypatch):
    note = vault / "note.md"
    note.write_text("a\nb\nc\n")
    link = vault / "link.md"
    link.symlink_to(note)
    roots = mounted_roots(vault)
    files = DiskFiles(roots, RecordingScope())
    second_save_waits_or_ended = threading.Event()
    lock_file, write_file = fcntl.flock, roots.write

    def announcing_flock(file, operation):
        if threading.current_thread() is not threading.main_thread():
            second_save_waits_or_ended.set()
        lock_file(file, operation)

    with ThreadPoolExecutor(max_workers=1) as other_thread:

        def write_once_the_second_save_began(path, content):
            """Hold the first save between its read and its write until the second one is under way."""
            if threading.current_thread() is threading.main_thread():
                second = other_thread.submit(files.write_over, str(link), "a\nb\nc changed\n", "a\nb\nc\n")
                second.add_done_callback(lambda _: second_save_waits_or_ended.set())
                second_save_waits_or_ended.wait()
            return write_file(path, content)

        monkeypatch.setattr(fcntl, "flock", announcing_flock)
        monkeypatch.setattr(roots, "write", write_once_the_second_save_began)
        files.write_over(str(note), "a changed\nb\nc\n", "a\nb\nc\n")

    assert note.read_text() == "a changed\nb\nc changed\n"


def test_a_write_protected_file_is_refused(vault):
    note = vault / "note.md"
    note.write_text("old")
    note.chmod(0o444)

    with pytest.raises(PermissionError):
        DiskFiles(mounted_roots(vault), RecordingScope()).write(str(note), "new")

    assert note.read_text() == "old"


def test_creating_outside_the_roots_raises_and_leaves_no_file_or_change(tmp_path, vault):
    scope = RecordingScope()

    with pytest.raises(ValueError, match="outside file roots"):
        DiskFiles(mounted_roots(vault), scope).create(tmp_path / "outside.tex", "x")

    assert not (tmp_path / "outside.tex").exists()
    assert scope.changes == []


def test_the_ceiling_is_the_mounted_root_else_home_for_a_host_only_path_else_refused(tmp_path, monkeypatch):
    home = tmp_path / "home"
    vault, elsewhere, outside = home / "vault", home / "elsewhere", tmp_path / "outside"
    for directory in (vault, elsewhere, outside):
        directory.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    roots = mounted_roots(vault, host_access=True)

    assert roots.ceiling_of(vault / "deep" / "main.tex") == vault.resolve()
    assert roots.ceiling_of(elsewhere / "imgs" / "a.png") == home
    assert roots.ceiling_of(elsewhere) == home
    with pytest.raises(ValueError, match="outside file roots"):
        roots.ceiling_of(outside / "main.tex")
    with pytest.raises(ValueError, match="outside file roots"):
        mounted_roots(vault).ceiling_of(elsewhere / "main.tex")


@pytest.mark.parametrize("name", ["", ".hidden", "..", "a/b", "a\\b", "a\x00b"])
def test_a_segment_is_one_visible_name_without_separators_or_control_characters(name):
    with pytest.raises(ValueError, match="Invalid name"):
        segment(name)


def test_a_segment_is_a_plain_name():
    assert segment("main.tex") == "main.tex"
