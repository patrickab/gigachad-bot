"""Runs git with captured output, a timeout and messages in English, and answers what a folder's repository is.

Commands that only read a checkout never lock its index, so they cannot fail a commit made meanwhile.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import TYPE_CHECKING

from lib.foundation import perf

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFAULT_TIMEOUT_SECONDS = 10

# `git status` heeds only the variable and `git diff` only the setting. Commands that must write the index ignore both.
_NO_OPTIONAL_LOCKS_ENV = {"GIT_OPTIONAL_LOCKS": "0"}
_NO_INDEX_REFRESH_ON_DIFF = ("-c", "diff.autoRefreshIndex=false")
# The options before a subcommand that take the next argument as their value.
_GLOBAL_OPTIONS_WITH_VALUE = frozenset({"-c", "-C", "--git-dir", "--work-tree", "--namespace", "--config-env", "--attr-source"})


def _subcommand(args: tuple[str, ...]) -> str:
    remaining = iter(args)
    for argument in remaining:
        if argument in _GLOBAL_OPTIONS_WITH_VALUE:
            next(remaining, None)
        elif not argument.startswith("-"):
            return argument
    return "(none)"


def run_git(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    text: bool = True,
    check: bool = True,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
    stdin: str | None = None,
) -> subprocess.CompletedProcess:
    """Run git in *directory*, with *env* added to the inherited environment.

    *errors* is how text output that is not UTF-8 is decoded, as for `bytes.decode`: by default it raises.
    """
    # Only the subcommand is recorded: arguments may hold paths and messages.
    with perf.measure("child.git", _subcommand(args)):
        return subprocess.run(
            ["git", *_NO_INDEX_REFRESH_ON_DIFF, "-C", str(directory), *args],
            capture_output=True, text=text, errors=errors, timeout=timeout, check=check, input=stdin,
            env={**os.environ, "LC_ALL": "C", **_NO_OPTIONAL_LOCKS_ENV, **(env or {})},
        )


class GitError(RuntimeError):
    """A git command failed, with git's own message (or the timeout/OS error)."""


def git_text(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
) -> str:
    """What git prints in *directory*, *errors* as in `run_git`. Any failure raises GitError."""
    try:
        return run_git(directory, *args, timeout=timeout, env=env, errors=errors).stdout
    except subprocess.CalledProcessError as exc:
        raise GitError((exc.stderr or exc.stdout or str(exc)).strip()) from exc
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise GitError(str(exc)) from exc


def snapshot_tree(folder: Path) -> str:
    """The git tree of the work tree *folder*'s files as they are, uncommitted and untracked ones included.

    The folder's index and files stay untouched and no hook runs. Untracked nested repositories are left out.
    """
    index = Path(git_text(folder, "rev-parse", "--path-format=absolute", "--git-path", "index").strip())
    with tempfile.TemporaryDirectory(prefix="git-snapshot-") as scratch:
        scratch_index = Path(scratch) / "index"
        # The copy keeps the file time, which spares git from reading every unchanged file.
        if index.exists():
            shutil.copy2(index, scratch_index)
        env = {"GIT_INDEX_FILE": str(scratch_index)}
        excluded = [f":(exclude,literal){path}" for path in _untracked_repositories(folder, env)]
        without_hooks = ("-c", "core.hooksPath=/dev/null")
        git_text(folder, *without_hooks, "add", "--all", "--", ".", *excluded, env=env, timeout=None)
        return git_text(folder, *without_hooks, "write-tree", env=env, timeout=None).strip()


def _untracked_repositories(folder: Path, env: Mapping[str, str]) -> list[str]:
    # `git add` refuses such a repository without a commit and stages one with a commit as a gitlink.
    # Bytes: text mode would turn a carriage return in a path into a newline.
    try:
        listing = run_git(
            folder, "ls-files", "--others", "--exclude-standard", "-z", env=env, text=False, timeout=None
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise GitError(os.fsdecode(exc.stderr).strip()) from exc
    # Git lists a nested repository as one entry with a trailing slash, any other untracked entry is a file
    return [os.fsdecode(path).removesuffix("/") for path in listing.split(b"\0") if path.endswith(b"/")]


def git_ok(directory: Path, *args: str) -> bool:
    try:
        git_text(directory, *args)
    except GitError:
        return False
    return True


def main_checkout(directory: Path) -> Path | None:
    """The clone whose worktree holds *directory*, the same for every worktree of a repository; None outside a work tree.

    A repository without a `.git` folder (bare clone, separate git dir) has no such clone: the worktree's own top answers.
    """
    try:
        answer = git_text(directory, "rev-parse", "--path-format=absolute", "--git-common-dir", "--show-toplevel")
        common_dir, top = answer.splitlines()
    except GitError:
        return None
    common = Path(common_dir)
    return common.parent if common.name == ".git" else Path(top)


# Per folder the git dir its answer was given for, and the answer.
_remembered_checkouts: dict[Path, tuple[Path, Path]] = {}


def remembered_main_checkout(directory: Path) -> Path | None:
    """`main_checkout` without starting git for a *directory* it answered before, while that belongs to the same git dir.

    A later change of `core.bare` or `core.worktree` goes unnoticed.
    """
    if not os.path.isdir(directory):
        return None
    try:
        git_dir = _nearest_git_dir(directory.resolve())
    except (OSError, ValueError):
        return main_checkout(directory)
    if git_dir is None:
        return None
    # Git skips a marker without a valid git dir and answers for a repository further up.
    is_valid_git_dir = (git_dir / "HEAD").is_file()
    if not is_valid_git_dir:
        return main_checkout(directory)

    remembered = _remembered_checkouts.get(directory)
    if remembered is not None and remembered[0] == git_dir:
        return remembered[1]
    checkout = main_checkout(directory)
    # A failure is not remembered: a timeout must not hide a repository until the process ends.
    if checkout is not None:
        _remembered_checkouts[directory] = (git_dir, checkout)
    return checkout


def _nearest_git_dir(directory: Path) -> Path | None:
    """The git dir named by the nearest `.git` at or above *directory*: a folder, or a file pointing to it (worktree, submodule)."""
    for folder in (directory, *directory.parents):
        marker = folder / ".git"
        if marker.is_file():
            return folder / marker.read_text(encoding="utf-8").removeprefix("gitdir:").strip()
        if marker.is_dir():
            return marker.resolve()
    return None


def repository_top(directory: Path) -> Path | None:
    """The top of the work tree that holds *directory*, None outside one."""
    try:
        return Path(git_text(directory, "rev-parse", "--show-toplevel").strip())
    except GitError:
        return None
