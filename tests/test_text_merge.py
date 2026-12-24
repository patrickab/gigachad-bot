import pytest

from lib.text_merge import merge_theirs


@pytest.mark.parametrize(
    ("base", "ours", "theirs", "merged"),
    [
        pytest.param("a\nb\nc\n", "A\nb\nc\n", "a\nb\nC\n", "A\nb\nC\n", id="both-sides-kept"),
        pytest.param("a\nb\nc\nd\ne\n", "a\nb\nc\nd\nE\n", "X\nb\nc\nd\ne\n", "X\nb\nc\nd\nE\n", id="our-other-edits-kept"),
        pytest.param("a\nb\nc\n", "ours\nb\nc\n", "theirs\nb\nc\n", "theirs\nb\nc\n", id="conflict-takes-theirs"),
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
