"""Drop a merged factory task's code from its repository before the task is deleted.

- Consumes the core's `TaskView.merged` (the commit the task's last merge landed; the view names no earlier one),
  `TaskView.settings.branch` (its target) and `git` in the repo's main checkout
- Provides `check_revert(repo, commit, target)` (a dry run, the checkout's files and staged changes untouched) and
  `revert_merge(repo, commit, target)`: the same check, then `git revert --no-edit <commit>` unless its change is gone
  already. A failed revert is aborted, leaves the tree as it was and raises `RevertError`
- The task is gone once the revert runs, so the dry run has to find every reason git would refuse it for
- A target that is not checked out raises `RevertError`: the revert would land on whatever branch is. So does a commit
  that is not on the target: the task's wave is not merged, or an earlier release landed it squashed
- An operation the owner has open (a revert, merge, ...) refuses the revert and is never aborted
"""

import os
from pathlib import Path
import subprocess


class RevertError(Exception):
    """The merge could not be reverted; the task must not be deleted."""


def _git(repo: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=False)  # noqa: S603, S607


# What git keeps in its directory while an operation waits for the user -> how to call it.
_OPEN_OPERATIONS = {
    "REVERT_HEAD": "revert",
    "MERGE_HEAD": "merge",
    "CHERRY_PICK_HEAD": "cherry-pick",
    "rebase-merge": "rebase",
    "rebase-apply": "rebase",
    "sequencer": "revert or cherry-pick",
}


def _refusal(commit: str, reason: str) -> RevertError:
    return RevertError(f"Could not revert {commit[:8]}: {reason}")


def _last_line(result: subprocess.CompletedProcess[str]) -> str:
    lines = (result.stderr or result.stdout).strip().splitlines()
    return lines[-1] if lines else f"git exited with {result.returncode}"


def _refuse_open_operation(repo: str, commit: str) -> None:
    git_dir = _git(repo, "rev-parse", "--absolute-git-dir")
    if git_dir.returncode != 0:
        raise _refusal(commit, _last_line(git_dir))
    for name, operation in _OPEN_OPERATIONS.items():
        if (Path(git_dir.stdout.strip()) / name).exists():
            raise _refusal(commit, f"a {operation} is in progress in {repo}, finish or abort it first")


def _refuse_other_branch(repo: str, commit: str, target: str) -> None:
    if _git(repo, "symbolic-ref", "--quiet", "HEAD").stdout.strip() != f"refs/heads/{target}":
        raise _refusal(commit, f"its target branch {target} is not checked out in {repo}")
    if _git(repo, "merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        raise _refusal(commit, f"it is not on {target} (its wave is not merged, or an earlier release landed it squashed)")
    if _git(repo, "rev-parse", "--verify", "--quiet", f"{commit}^2").returncode == 0:
        raise _refusal(commit, "it is a merge commit")


def _is_reverted(repo: str, commit: str) -> bool:
    reverts = _git(repo, "log", "--fixed-strings", f"--grep=This reverts commit {commit}", "--format=%H", f"{commit}..HEAD")
    return bool(reverts.stdout.strip())


def _reverted_tree(repo: str, commit: str) -> str:
    """The tree HEAD has once *commit* is reverted."""
    merge = _git(repo, "merge-tree", "--write-tree", f"--merge-base={commit}", "HEAD", f"{commit}^")
    if merge.returncode != 0:
        raise _refusal(commit, "it conflicts with later changes")
    return merge.stdout.strip()


def _ignored_files_in_the_way(repo: str, reverted_tree: str) -> list[str]:
    """Ignored files at paths the revert adds back: git writes over them without a word."""
    added = _git(repo, "diff", "--name-only", "--no-renames", "--diff-filter=A", "-z", "HEAD", reverted_tree)
    occupied = [path for path in added.stdout.split("\0") if path and os.path.lexists(Path(repo) / path)]
    if not occupied:
        return []
    ignored = _git(repo, "--literal-pathspecs", "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "--", *occupied)
    return [path for path in ignored.stdout.split("\0") if path]


def _refuse_colliding_changes(repo: str, commit: str, reverted_tree: str) -> None:
    """Refuse uncommitted changes `git revert` would stop at: anything staged, and files the revert writes."""
    if _git(repo, "diff", "--cached", "--quiet").returncode != 0:
        raise _refusal(commit, f"{repo} has staged changes, commit or unstage them first")
    # read-tree compares file times, not contents: without the refresh a file merely touched would count as changed.
    _git(repo, "update-index", "-q", "--refresh")
    checkout = _git(repo, "read-tree", "--dry-run", "-m", "-u", "HEAD", reverted_tree)
    if checkout.returncode != 0:
        raise _refusal(commit, f"uncommitted changes in {repo} are in its way ({_last_line(checkout)})")
    if ignored_files := _ignored_files_in_the_way(repo, reverted_tree):
        raise _refusal(commit, f"it would overwrite the ignored file {ignored_files[0]} in {repo}")


def check_revert(repo: str, commit: str, target: str) -> bool:
    """Whether reverting *commit* on *target* is pending and applies cleanly, decided without touching the checkout (a
    changed file reloads the dev server mid-request). `RevertError` when it cannot, False when its change is gone already."""
    _refuse_open_operation(repo, commit)
    _refuse_other_branch(repo, commit, target)
    if _is_reverted(repo, commit):
        return False
    reverted_tree = _reverted_tree(repo, commit)
    if reverted_tree == _git(repo, "rev-parse", "HEAD^{tree}").stdout.strip():
        return False
    _refuse_colliding_changes(repo, commit, reverted_tree)
    return True


def revert_merge(repo: str, commit: str, target: str) -> bool:
    """Revert *commit* in *repo*'s checkout of *target*. False when its change is gone already."""
    if not check_revert(repo, commit, target):
        return False
    result = _git(repo, "revert", "--no-edit", commit)
    if result.returncode != 0:
        is_own_revert_open = _git(repo, "rev-parse", "--verify", "--quiet", "REVERT_HEAD").stdout.strip() == commit
        if is_own_revert_open:
            _git(repo, "revert", "--abort")
        raise _refusal(commit, _last_line(result))
    return True
