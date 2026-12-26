"""Tests of the ignore-aware listing: a `.gitignore` line pathspec rejects does not cost the listing or its neighbours."""

import logging

import pytest

from lib.host_files.file_walk import walk_files


@pytest.mark.parametrize("invalid_line", ["!", "foo\\", "[z-a]"])
def test_an_invalid_gitignore_line_leaves_the_other_lines_in_force(tmp_path, caplog, invalid_line):
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text(f"before.log\n{invalid_line}\nafter.log\n", encoding="utf-8")
    for name in ("before.log", "after.log", "foo", "kept.txt"):
        (tmp_path / name).touch()

    with caplog.at_level(logging.WARNING, logger="lib.host_files.file_walk"):
        listed = {entry.name for entry in walk_files(tmp_path)}

    assert listed == {".gitignore", "foo", "kept.txt"}
    assert str(gitignore) in caplog.text
