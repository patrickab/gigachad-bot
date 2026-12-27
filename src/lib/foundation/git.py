"""One way to run git: captured output, a timeout, and a locale-independent environment.

Commands that only read a checkout never lock or rewrite its index, so they cannot fail a commit an agent makes meanwhile.
Each command is recorded as `child.git` under its subcommand alone, never with its arguments (contract perf-records).
`snapshot_tree` turns a folder's files as they are into a tree, on an index of its own.

`remembered_main_checkout` keeps answers for the life of the process and compares each with the folder's current git dir,
so thread lists (``file_roots``) start no git for repositories they know.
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
    """The git subcommand among *args*, past any global options."""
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
    """Run ``git -C directory *args`` with `LC_ALL=C`, *env* added over the inherited environment, *stdin* as its input.

    *errors* is how text output that is not UTF-8 is decoded, as for `bytes.decode`: by default it raises.
    """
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
    """Stdout of ``git -C directory *args``, *errors* as in `run_git`. Any failure raises GitError with git's stderr (else stdout)."""
    try:
        return run_git(directory, *args, timeout=timeout, env=env, errors=errors).stdout
    except subprocess.CalledProcessError as exc:
        raise GitError((exc.stderr or exc.stdout or str(exc)).strip()) from exc
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise GitError(str(exc)) from exc


def snapshot_tree(folder: Path) -> str:
    """Tree of the work tree *folder*'s files as they are, uncommitted and untracked ones included.

    - Staged in a scratch copy of the index: the folder's own index and files stay untouched, no repository hook runs
    - Untracked nested repositories are left out: git refuses one without a commit and stages one with a commit as a gitlink
    - Any git failure raises GitError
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
    """Untracked folders below *folder* that are git repositories of their own, at any depth."""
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
    """Whether ``git -C directory *args`` succeeds, e.g. a ``rev-parse --verify`` probe."""
    try:
        git_text(directory, *args)
    except GitError:
        return False
    return True


def main_checkout(directory: Path) -> Path | None:
    """The primary checkout of the repository whose work tree holds *directory*, None outside a work tree.

    - A linked worktree maps to the clone it branched off, so every worktree of a repository shares one answer
    - A repository without a `.git` folder (bare clone, separate git dir) has no primary checkout: its own top answers
    """
    try:
        answer = git_text(directory, "rev-parse", "--path-format=absolute", "--git-common-dir", "--show-toplevel")
        common_dir, top = answer.splitlines()
    except GitError:
        return None
    common = Path(common_dir)
    return common.parent if common.name == ".git" else Path(top)


# Per folder the git dir its answer was given for and the primary checkout. Only `remembered_main_checkout` uses it.
_remembered_checkouts: dict[Path, tuple[Path, Path]] = {}


def remembered_main_checkout(directory: Path) -> Path | None:
    """`main_checkout`, which asks git again only when *directory* belongs to another git dir than at its last answer.

    - Failures are not remembered: a timeout must not hide a repository until the worker restarts
    - An edited `core.bare` or `core.worktree` goes unnoticed
    """
    if not os.path.isdir(directory):
        return None
    try:
        git_dir = _nearest_git_dir(directory.resolve())
    except (OSError, ValueError):
        return main_checkout(directory)
    if git_dir is None:
        return None
    # git skips a marker without a valid git dir and answers for a repository further up
    is_valid_git_dir = (git_dir / "HEAD").is_file()
    if not is_valid_git_dir:
        return main_checkout(directory)

    remembered = _remembered_checkouts.get(directory)
    if remembered is not None and remembered[0] == git_dir:
        return remembered[1]
    checkout = main_checkout(directory)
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
    """The top of the work tree holding *directory*, None outside one."""
    try:
        return Path(git_text(directory, "rev-parse", "--show-toplevel").strip())
    except GitError:
        return None
