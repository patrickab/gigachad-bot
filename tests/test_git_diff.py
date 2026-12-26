"""The diff viewer lists a repository's changes and builds one patch per file."""

import os

import pytest

from backend.routes import file_git as file_git_route
from lib.foundation.git_worktree import status as worktree_status
from lib.host_files.git_diff import UnsupportedDiffContent, changed_files, file_contents, file_patch, head_commit, line_counts
from tests.support.file_roots import mounted_roots
from tests.support.git import git
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401


@pytest.fixture
def repository(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "kept.txt").write_text("one\ntwo\n")
    (tmp_path / "gone.txt").write_text("bye\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path.resolve()


def listed_files(directory):
    """Files the diff route lists for *directory*, by path."""
    roots = mounted_roots(directory)
    client = route_client(file_git_route.router, overrides={file_git_route.get_file_roots: roots})
    listing = client.get("/api/fileroots/diff/files", params={"root": str(directory)}).json()
    return {file["path"]: file for file in listing["files"]}


def test_stamps_of_unwritten_and_deleted_files_change_only_when_head_moves(repository):
    (repository / "kept.txt").write_text("ONE\ntwo\n")
    git(repository, "add", "kept.txt")
    (repository / "kept.txt").write_text("ONE\nTWO\n")
    (repository / "gone.txt").unlink()

    before = listed_files(repository)
    unmoved = listed_files(repository)
    git(repository, "commit", "-q", "-m", "first line only")
    after_partial_commit = listed_files(repository)
    git(repository, "reset", "-q", "--soft", "HEAD~1")
    after_reset = listed_files(repository)

    for path in ("kept.txt", "gone.txt"):
        assert unmoved[path]["stamp"] == before[path]["stamp"]
        assert after_partial_commit[path]["stamp"] != before[path]["stamp"]
        assert after_reset[path]["stamp"] != after_partial_commit[path]["stamp"]


def test_repository_without_commits_is_listed(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "staged.txt").write_text("a\nb\n")
    git(tmp_path, "add", "staged.txt")
    (tmp_path / "new.txt").write_text("c\n")

    files = listed_files(tmp_path)

    assert {path: (file["status"], file["added"]) for path, file in files.items()} == {
        "staged.txt": ("added", 2), "new.txt": ("untracked", 1),
    }


def test_changes_are_classified_and_sorted(repository):
    (repository / "kept.txt").write_text("one\nTWO\n")
    (repository / "gone.txt").unlink()
    (repository / "new.txt").write_text("hello")

    files = {file.path: file.status for file in changed_files(repository)}

    assert files == {"gone.txt": "deleted", "kept.txt": "modified", "new.txt": "untracked"}


def test_line_counts_cover_tracked_untracked_renamed_and_binary_files(repository):
    (repository / "kept.txt").write_text("one\nTWO\nthree\n")
    (repository / "gone.txt").unlink()
    (repository / "new.txt").write_text("a\nb")
    (repository / "blob.bin").write_bytes(b"\0\1")
    (repository / "old.txt").write_text("1\n2\n3\n4\n")
    git(repository, "add", "old.txt")
    git(repository, "commit", "-q", "-m", "old")
    git(repository, "mv", "old.txt", "moved.txt")

    counts = line_counts(repository, changed_files(repository), head_commit(repository))

    assert counts == {"kept.txt": (2, 1), "gone.txt": (0, 1), "new.txt": (2, 0), "moved.txt": (0, 0)}


def test_only_changes_below_the_inspected_directory_are_listed(repository):
    (repository / "sub").mkdir()
    (repository / "sub" / "inner.txt").write_text("x\n")
    (repository / "outer.txt").write_text("y\n")

    assert [file.path for file in changed_files(repository / "sub")] == ["inner.txt"]


def test_directory_outside_a_repository_has_no_file_list(tmp_path):
    assert changed_files(tmp_path.resolve()) is None


def test_patches_cover_modified_untracked_and_deleted_files(repository):
    (repository / "kept.txt").write_text("one\nTWO\n")
    (repository / "gone.txt").unlink()
    (repository / "new.txt").write_text("hello")

    assert "-two\n+TWO" in file_patch(repository, "kept.txt")[1]
    assert "-bye" in file_patch(repository, "gone.txt")[1]
    status, patch = file_patch(repository, "new.txt")
    assert status == "untracked"
    assert "+hello\n\\ No newline at end of file" in patch


def test_binary_and_unchanged_files_have_no_patch(repository):
    (repository / "image.bin").write_bytes(b"\0\1\2")

    assert file_patch(repository, "image.bin") is None
    assert file_patch(repository, "kept.txt") is None


def test_reading_changes_leaves_the_index_untouched(repository):
    """A rewrite of the index takes its lock, on which an agent's commit at that moment fails."""
    (repository / "gone.txt").write_text("changed\n")
    os.utime(repository / "kept.txt", (1, 1))
    index = repository / ".git" / "index"
    before = index.read_bytes()

    files = changed_files(repository)
    line_counts(repository, files, head_commit(repository))
    file_patch(repository, "gone.txt")
    worktree_status(repository, None)

    assert index.read_bytes() == before


def test_a_file_that_is_not_utf8_has_a_patch(repository):
    (repository / "kept.txt").write_bytes("one\nMüller\n".encode("latin-1"))

    status, patch = file_patch(repository, "kept.txt")

    assert status == "modified"
    assert "+M\N{REPLACEMENT CHARACTER}ller" in patch.splitlines()


def test_contents_pair_head_with_working_tree(repository):
    (repository / "kept.txt").write_text("one\nTWO\n")
    (repository / "new.txt").write_text("hello")

    assert file_contents(repository, "kept.txt") == ("one\ntwo\n", "one\nTWO\n")
    assert file_contents(repository, "new.txt") == ("", "hello")


def test_contents_follow_renames_to_the_original_head_file(repository):
    git(repository, "mv", "kept.txt", "moved.txt")
    (repository / "moved.txt").write_text("one\ntwo\nthree\n")

    assert file_contents(repository, "moved.txt") == ("one\ntwo\n", "one\ntwo\nthree\n")


def test_contents_of_unborn_repository_have_empty_base(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a\n")

    assert file_contents(tmp_path, "a.txt") == ("", "a\n")


def test_contents_reject_unsupported_files(repository, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "secret.txt").write_text("s")
    (repository / "link.txt").symlink_to(outside / "secret.txt")
    (repository / "linkdir").symlink_to(outside, target_is_directory=True)
    (repository / "bin.dat").write_bytes(b"a\0b")
    (repository / "big.txt").write_text("x" * 1_000_001)
    (repository / "gone.txt").unlink()

    for path in ["../x", "/etc/passwd", "link.txt", "linkdir/secret.txt", "bin.dat", "big.txt", "gone.txt", "missing.txt", ""]:
        with pytest.raises(UnsupportedDiffContent):
            file_contents(repository, path)


def test_contents_reject_renamed_baseline_outside_mount(repository):
    mount = repository / "mount"
    mount.mkdir()
    git(repository, "mv", "kept.txt", "mount/kept.txt")

    with pytest.raises(UnsupportedDiffContent, match="Original path is outside the mount"):
        file_contents(mount, "kept.txt")
