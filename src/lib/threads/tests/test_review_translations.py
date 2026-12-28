"""`lib.threads.review_translations`: which code of the reviewed tree the cheap model gets beside a finding."""

from pathlib import Path

import pytest

from lib.factory_client.factory_workspaces import SEVERITIES, WorkspaceFinding
from lib.foundation.git import snapshot_tree
from lib.threads.review_translations import CONTEXT_LINES, MAX_CODE_CHARACTERS, translation_request
from tests.support.git import git

LINE_COUNT = 200
PLACE = 100


@pytest.fixture(name="repository")
def repository_fixture(tmp_path: Path) -> Path:
    """A repository whose reviewed files are open work, in no commit."""
    repository = tmp_path / "repository"
    repository.mkdir()
    git(repository, "init", "--quiet")
    (repository / "long.py").write_text("".join(f"reviewed_{number}\n" for number in range(1, LINE_COUNT + 1)))
    (repository / "wide.js").write_text("x" * 10 * MAX_CODE_CHARACTERS)
    (repository / "image.bin").write_bytes(b"reviewed\0")
    (tmp_path / "outside.py").write_text("reviewed_outside\n")
    return repository


def _finding(file: str, line: int | None, finding_id: str = "f-one") -> WorkspaceFinding:
    severity = SEVERITIES[0]
    claim = {"claim": "loses the note", "failing_scenario": "Save twice", "fix": "Keep the revision"}
    return WorkspaceFinding.model_validate({"id": finding_id, "file": file, "line": line, "severity": severity} | claim)


def test_the_request_holds_each_finding_whole_with_the_reviewed_lines_around_its_place(repository):
    tree = snapshot_tree(repository)
    (repository / "long.py").write_text("changed since\n")

    request = translation_request([_finding("long.py", PLACE)], repository, tree)

    first, last = PLACE - CONTEXT_LINES, PLACE + CONTEXT_LINES
    code = "\n".join(f"{number}: reviewed_{number}" for number in range(first, last + 1))
    assert f"<code>\n{code}\n</code>" in request
    assert "changed since" not in request
    assert all(part in request for part in ("f-one", "long.py:100", "loses the note", "Save twice", "Keep the revision"))


def test_a_finding_carried_over_stands_without_code_beside_a_new_one_with_it(repository):
    findings = [_finding("long.py", PLACE, "f-carried"), _finding("long.py", PLACE, "f-new")]

    request = translation_request(findings, repository, snapshot_tree(repository), frozenset({"f-carried"}))

    carried_over, new = request.split('<finding id="f-new">')
    assert "loses the note" in carried_over
    assert "<code>" not in carried_over
    assert f"{PLACE}: reviewed_{PLACE}" in new


@pytest.mark.parametrize(
    ("file", "line"),
    [
        ("long.py", None),
        ("long.py", LINE_COUNT + 100),
        ("missing.py", 1),
        ("", 1),
        ("../outside.py", 1),
        ("image.bin", 1),
    ],
)
def test_a_place_without_readable_code_leaves_the_finding_alone(repository, file, line):
    request = translation_request([_finding(file, line)], repository, snapshot_tree(repository))
    assert "loses the note" in request
    assert "<code>" not in request


def test_a_path_out_of_the_repository_gives_no_code(repository):
    finding = _finding(str(repository.parent / "outside.py"), 1)
    assert "<code>" not in translation_request([finding], repository, snapshot_tree(repository))


@pytest.mark.parametrize("tree", [None, "0" * 40])
def test_an_unknown_tree_gives_no_code(repository, tree):
    request = translation_request([_finding("long.py", PLACE)], repository, tree)
    assert "loses the note" in request
    assert "<code>" not in request


def test_the_code_of_a_request_is_bounded(repository):
    tree = snapshot_tree(repository)
    without_code = [_finding("wide.js", None), *(_finding("long.py", None, f"f-{number}") for number in range(100))]
    with_code = [_finding("wide.js", 1), *(_finding("long.py", PLACE, f"f-{number}") for number in range(100))]

    request = translation_request(with_code, repository, tree)

    assert request.count("<finding ") == len(with_code)
    # Beside the code each finding with a place grows by its line number and the tags.
    room_for_tags = 50 * len(with_code)
    added_characters = len(request) - len(translation_request(without_code, repository, tree))
    assert 0 < added_characters <= MAX_CODE_CHARACTERS + room_for_tags
