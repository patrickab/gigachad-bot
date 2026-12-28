"""The shared atomic file write: whole content, unique temporary names, exact mode, old content kept on failure."""

from __future__ import annotations

import os
from pathlib import Path
import stat

import pytest

from lib.foundation import atomic_write
from lib.foundation.atomic_write import write_atomically


def test_write_leaves_the_whole_content_and_no_temporary_file(tmp_path: Path):
    target = tmp_path / "state.json"
    target.write_bytes(b"old")

    write_atomically(target, b"new content")

    assert target.read_bytes() == b"new content"
    assert [path.name for path in tmp_path.iterdir()] == ["state.json"]


def test_two_writes_of_one_target_use_different_temporary_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    target = tmp_path / "kernel.json"
    staged_names = []
    real_replace = os.replace

    def recording_replace(source: Path, destination: Path) -> None:
        staged_names.append(Path(source).name)
        real_replace(source, destination)

    monkeypatch.setattr(atomic_write.os, "replace", recording_replace)

    write_atomically(target, b"one")
    write_atomically(target, b"two")

    assert len(set(staged_names)) == 2


def test_target_with_a_name_at_the_length_limit_is_written(tmp_path: Path):
    target = tmp_path / ("a" * 251 + ".pdf")

    write_atomically(target, b"content")

    assert target.read_bytes() == b"content"
    assert [path.name for path in tmp_path.iterdir()] == [target.name]


@pytest.mark.parametrize("mode", [0o600, 0o640, 0o755])
def test_asked_mode_is_the_targets_mode(tmp_path: Path, mode: int):
    target = tmp_path / "config.yaml"
    target.write_bytes(b"old")
    target.chmod(0o644)

    write_atomically(target, b"new", mode=mode)

    assert stat.S_IMODE(target.stat().st_mode) == mode


def test_a_failed_rename_keeps_the_old_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    target = tmp_path / "models.json"
    target.write_bytes(b"old")

    def failing_replace(source: Path, destination: Path) -> None:
        raise OSError("rename failed")

    monkeypatch.setattr(atomic_write.os, "replace", failing_replace)

    with pytest.raises(OSError, match="rename failed"):
        write_atomically(target, b"new")

    assert target.read_bytes() == b"old"
    assert [path.name for path in tmp_path.iterdir()] == ["models.json"]
