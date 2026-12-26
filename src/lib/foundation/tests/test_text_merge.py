"""`text_merge`: which side's text a merge keeps, and that a git that cannot merge raises instead of answering a text."""

import subprocess

import pytest

from lib.foundation import text_merge
from lib.foundation.text_merge import TextMergeConflict, TextMergeError, merge_separate, merge_theirs


@pytest.mark.parametrize(
    ("base", "ours", "theirs", "merged"),
    [
        pytest.param("a\nb\nc\n", "A\nb\nc\n", "a\nb\nC\n", "A\nb\nC\n", id="both-sides-kept"),
        pytest.param("a\nb\nc\nd\ne\n", "a\nb\nc\nd\nE\n", "X\nb\nc\nd\ne\n", "X\nb\nc\nd\nE\n", id="our-other-edits-kept"),
        pytest.param("a\nb\nc\n", "ours\nb\nc\n", "theirs\nb\nc\n", "theirs\nb\nc\n", id="conflict-takes-theirs"),
        pytest.param("a\nb\n", "a\nb\nours\n", "a\nB\n", "a\nB\nours\n", id="our-line-below-their-edit-kept"),
        pytest.param("a\nb\n", "a\nours\nb\n", "a\nB\n", "a\nours\nB\n", id="our-line-above-their-edit-kept"),
        pytest.param("a\nb\nc\n", "a\nB\nc\n", "a\nb\nC\n", "a\nB\nC\n", id="edits-of-neighbouring-lines-kept"),
        pytest.param("a\nb\nc\n", "a\nb\nours\nc\n", "a\n", "a\n", id="our-line-inside-their-removal-goes"),
        pytest.param("a\n", "b\n", "b\n", "b\n", id="same-edit-on-both-sides"),
        pytest.param("a\n", "a\n", "a\n", "a\n", id="nothing-changed"),
        pytest.param("", "ours\n", "theirs\n", "theirs\n", id="empty-base-conflict-takes-theirs"),
        pytest.param("", "", "theirs\n", "theirs\n", id="empty-base-only-theirs-changed"),
        pytest.param("", "ours\n", "", "ours\n", id="empty-base-only-ours-changed"),
    ],
)
def test_a_merge_keeps_both_sides_and_takes_theirs_on_conflict(base, ours, theirs, merged):
    assert merge_theirs(base, ours, theirs) == merged


def test_a_final_newline_only_one_side_has_is_not_an_edit():
    # Base without a final newline (the buffer always has one): the user's edit next to the end survives an append.
    assert merge_theirs("a\nb\nc\nd", "a\nb\nC\nd\n", "a\nb\nc\nd\ne") == "a\nb\nC\nd\ne\n"
    # The agent dropped the final newline and changed nothing else.
    assert merge_theirs("a\nb\nc\nd\n", "a\nb\nC\nd\n", "a\nb\nc\nd") == "a\nb\nC\nd\n"


@pytest.mark.parametrize(
    ("base", "ours", "theirs", "merged"),
    [
        pytest.param("a\nb\nc\n", "A\nb\nc\n", "a\nb\nC\n", "A\nb\nC\n", id="both-sides-kept"),
        pytest.param("a\n", "b\n", "b\n", "b\n", id="same-edit-on-both-sides"),
        pytest.param("a\nb\nc", "A\nb\nc", "a\nb\nC", "A\nb\nC", id="no-final-newline-stays-missing"),
        pytest.param("a\nb\nc", "A\nb\nc\n", "a\nb\nC", "A\nb\nC\n", id="we-added-the-final-newline"),
        pytest.param("a\nb\nc\n", "A\nb\nc\n", "a\nb\nc", "A\nb\nc", id="they-dropped-the-final-newline"),
        pytest.param("", "", "theirs\n", "theirs\n", id="empty-base-only-theirs-changed"),
    ],
)
def test_separate_changes_merge(base, ours, theirs, merged):
    assert merge_separate(base, ours, theirs) == merged


@pytest.mark.parametrize(
    ("base", "ours", "theirs"),
    [
        pytest.param("a\nb\nc\n", "ours\nb\nc\n", "theirs\nb\nc\n", id="same-line"),
        pytest.param("a\nb\n", "a\n", "a\nB\n", id="removed-line-changed-by-the-other"),
        pytest.param("a\nb\nc\nd\ne\n", "1\nb\nc\nd\n2\n", "3\nb\nc\nd\n4\n", id="several-conflicts"),
        pytest.param("", "ours\n", "theirs\n", id="empty-base"),
    ],
)
def test_changes_to_the_same_lines_are_refused(base, ours, theirs):
    with pytest.raises(TextMergeConflict):
        merge_separate(base, ours, theirs)


def git_is_missing(command: list[str], **_options: object) -> subprocess.CompletedProcess[bytes]:
    raise FileNotFoundError(2, "No such file or directory", command[0])


def git_times_out(command: list[str], **_options: object) -> subprocess.CompletedProcess[bytes]:
    raise subprocess.TimeoutExpired(command, 10)


def git_fails_after_partial_output(command: list[str], **_options: object) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(command, 255, stdout=b"half a mer", stderr=b"error: cannot merge")


@pytest.mark.parametrize("merge", [merge_theirs, merge_separate])
@pytest.mark.parametrize("run_git", [git_is_missing, git_times_out, git_fails_after_partial_output])
def test_a_git_that_cannot_merge_raises(monkeypatch: pytest.MonkeyPatch, run_git, merge):
    monkeypatch.setattr(text_merge.subprocess, "run", run_git)
    with pytest.raises(TextMergeError):
        merge("a\n", "ours\n", "theirs\n")
