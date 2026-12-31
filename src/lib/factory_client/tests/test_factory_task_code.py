"""The diff and export of a factory task's code, read from throwaway repositories."""

from dataclasses import replace
from pathlib import Path

import pytest

from lib.factory_client.factory_task_code import MAX_PATCH_CHARS, FactoryTaskRef, TaskCodeUnavailable, export_task_code, task_diff
from lib.foundation.git import snapshot_tree
from tests.support.git import git

TASK_ID = "6f1c2a3b-4d5e-4f60-8a7b-9c0d1e2f3a4b"


def _commit(directory: Path, message: str, files: dict[str, str]) -> str:
    for name, content in files.items():
        (directory / name).write_text(content)
    git(directory, "add", ".")
    git(directory, "commit", "-qm", message)
    return git(directory, "rev-parse", "HEAD")


@pytest.fixture
def worktree(tmp_path) -> Path:
    return tmp_path / "worktree"


@pytest.fixture
def task(tmp_path, worktree) -> FactoryTaskRef:
    """A task whose worktree holds one commit, an edit and an untracked file."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    _commit(repo, "base", {"a.txt": "one\n", "edit.txt": "old\n"})
    git(repo, "worktree", "add", "-q", "-b", "task", str(worktree))
    _commit(worktree, "task", {"feature.txt": "f1\nf2\n"})
    _commit(repo, "main moves on", {"a.txt": "two\n"})
    (worktree / "edit.txt").write_text("new\nmore\n")
    (worktree / "untracked.txt").write_text("u\n")
    return FactoryTaskRef(id=TASK_ID, repo=str(repo), branch="task", target="main", merged=None)


def _counts(task: FactoryTaskRef) -> dict[str, tuple[int, int]]:
    return {file.path: (file.added, file.removed) for file in task_diff(task).files}


BRANCH_ONLY = {"feature.txt": (2, 0)}


def test_a_live_worktree_diffs_its_snapshot_and_stays_untouched(task, worktree):
    index = Path(git(worktree, "rev-parse", "--path-format=absolute", "--git-path", "index"))
    status, index_bytes = git(worktree, "status", "--porcelain"), index.read_bytes()

    diff = task_diff(task)

    counts = {file.path: (file.added, file.removed) for file in diff.files}
    assert counts == {"feature.txt": (2, 0), "edit.txt": (2, 1), "untracked.txt": (1, 0)}
    assert diff.base == git(Path(task.repo), "merge-base", "task", "main")
    assert "b/untracked.txt" in diff.diff
    assert (git(worktree, "status", "--porcelain"), index.read_bytes()) == (status, index_bytes)


def test_the_patch_names_an_umlaut_file_by_the_path_of_the_file_list(task, worktree):
    (worktree / "für.md").write_text("x\n")

    diff = task_diff(task)

    assert "für.md" in {file.path for file in diff.files}
    assert "diff --git a/für.md b/für.md" in diff.diff.splitlines()
    assert "+++ b/für.md" in diff.diff.splitlines()


def test_a_file_that_is_not_utf8_is_in_the_patch(task, worktree):
    (worktree / "edit.txt").write_bytes("Müller\n".encode("latin-1"))

    assert "+M\N{REPLACEMENT CHARACTER}ller" in task_diff(task).diff.splitlines()


TOO_LARGE = "x\n" * MAX_PATCH_CHARS
HALF_THE_LIMIT = "x" * (MAX_PATCH_CHARS // 2)


@pytest.mark.parametrize(
    ("contents", "omitted"),
    [
        ({"0-first.txt": TOO_LARGE}, {"0-first.txt": "added"}),
        ({"edit.txt": TOO_LARGE, "z-last.txt": "z\n"}, {"edit.txt": "modified"}),
        ({"y.txt": HALF_THE_LIMIT, "z.txt": HALF_THE_LIMIT}, {"z.txt": "added"}),
        ({"uv.lock": TOO_LARGE, "z-last.txt": "z\n"}, {"uv.lock": "added"}),
    ],
)
def test_a_patch_over_the_limit_holds_whole_files_and_names_the_others(task, worktree, contents, omitted):
    whole_patch = task_diff(task).diff
    for name, content in contents.items():
        (worktree / name).write_text(content)

    diff = task_diff(task)

    assert len(diff.diff) <= MAX_PATCH_CHARS
    assert {file.path: file.status for file in diff.omitted} == omitted
    shown_files = {line.split(" b/")[1] for line in diff.diff.splitlines() if line.startswith("diff --git ")}
    assert shown_files == {file.path for file in diff.files} - omitted.keys()
    untouched_sections = [f"diff --git{section}" for section in whole_patch.split("diff --git")[1:] if "edit.txt" not in section]
    assert all(section in diff.diff for section in untouched_sections)


def test_a_stacked_task_diffs_only_its_own_files_against_the_factorys_base(task, worktree):
    git(worktree, "reset", "-q", "--hard", "main")
    (worktree / "untracked.txt").unlink()
    stack = _commit(worktree, "factory: stack", {"predecessor.txt": "p\n"})
    _commit(worktree, "own", {"own.txt": "o\n"})
    (worktree / "uncommitted.txt").write_text("u\n")

    diff = task_diff(task, factory_base=stack)

    assert {file.path for file in diff.files} == {"own.txt", "uncommitted.txt"}
    assert diff.base == stack
    assert "predecessor.txt" not in diff.diff


def test_a_folder_holding_another_branch_diffs_the_task_branch(task, worktree):
    git(worktree, "switch", "-q", "-c", "other")
    _commit(worktree, "other", {"other.txt": "x\n"})

    assert _counts(task) == BRANCH_ONLY


def test_a_branch_checked_out_in_another_folder_diffs_that_folder(task, worktree, tmp_path):
    git(worktree, "switch", "-q", "-c", "other")
    moved = tmp_path / "moved"
    git(Path(task.repo), "worktree", "add", "-q", str(moved), "task")
    (moved / "moved.txt").write_text("m\n")

    assert _counts(task) == BRANCH_ONLY | {"moved.txt": (1, 0)}


def test_a_removed_worktree_diffs_the_branch(task, worktree):
    git(Path(task.repo), "worktree", "remove", "--force", str(worktree))

    assert _counts(task) == BRANCH_ONLY


def test_a_merged_task_diffs_its_commit_against_its_parent(task, worktree):
    repo = Path(task.repo)
    git(repo, "worktree", "remove", "--force", str(worktree))
    git(repo, "branch", "-D", "task")
    merged = _commit(repo, "landed", {"landed.txt": "l\n"})

    assert _counts(replace(task, merged=merged)) == {"landed.txt": (1, 0)}


@pytest.mark.parametrize("gone", ["branch", "target"])
def test_missing_code_or_target_is_unavailable(task, worktree, gone):
    if gone == "branch":
        git(Path(task.repo), "worktree", "remove", "--force", str(worktree))
        git(Path(task.repo), "branch", "-D", "task")
    unavailable = task if gone == "branch" else replace(task, target=None)

    with pytest.raises(TaskCodeUnavailable):
        task_diff(unavailable)


NO_SUCH_COMMIT = "0" * 40


@pytest.mark.parametrize(
    ("target", "branch", "factory_base", "problem"),
    [
        ("gone", "task", None, "Target branch gone"),
        ("gone", "task", "main", "Target branch gone"),
        ("main", "gone", "main", "Branch gone"),
        ("main", "task", NO_SUCH_COMMIT, "The commit 00000000"),
    ],
)
def test_a_gone_ref_is_named(task, target, branch, factory_base, problem):
    with pytest.raises(TaskCodeUnavailable, match=problem):
        task_diff(replace(task, target=target, branch=branch), factory_base)


def test_a_worktree_on_a_branch_without_a_commit_is_unavailable(task, worktree):
    git(worktree, "update-ref", "-d", "refs/heads/task")

    with pytest.raises(TaskCodeUnavailable):
        task_diff(task)


@pytest.mark.parametrize(
    ("nested", "has_commit"),
    [
        pytest.param("nested", False, id="without a commit"),
        pytest.param("nested", True, id="with a commit"),
        pytest.param("folder/deeper/nested", False, id="inside an untracked folder"),
        pytest.param("odd[1]", True, id="glob characters"),
        pytest.param("carriage\rreturn", True, id="carriage return"),
    ],
)
def test_a_snapshot_leaves_out_nested_repositories(tmp_path, nested, has_commit):
    git(tmp_path, "init", "-q")
    repository = tmp_path / nested
    repository.mkdir(parents=True)
    git(repository, "init", "-q")
    (repository / "inner.txt").write_text("inner")
    if has_commit:
        git(repository, "add", ".")
        git(repository, "commit", "-qm", "inner")
    beside = (Path(nested).parent / "beside.txt").as_posix()
    (tmp_path / beside).write_text("beside")
    (tmp_path / "odd1").write_text("matched by `odd[1]` read as a glob")

    tree = snapshot_tree(tmp_path)

    assert set(git(tmp_path, "ls-tree", "-r", "--name-only", tree).splitlines()) == {beside, "odd1"}


def test_export_writes_the_snapshot_as_plain_files(task, tmp_path):
    worktrees = git(Path(task.repo), "worktree", "list")
    destination = tmp_path / "export"

    export_task_code(task, destination)

    names = {path.relative_to(destination).as_posix() for path in destination.rglob("*")}
    assert names == {"a.txt", "edit.txt", "feature.txt", "untracked.txt"}
    assert git(Path(task.repo), "worktree", "list") == worktrees
