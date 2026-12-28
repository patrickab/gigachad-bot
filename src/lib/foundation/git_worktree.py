"""Clones and their worktrees: clone, list, create, remove, and delete branches.

- Clones live in `~/git/<repository>`
- The clone (a directory holding a `.git` folder) is the integration checkout, worktrees branch off it
- Worktrees live in `~/git/worktrees/<repository>/<name>`, the same layout as the `worktree` agent skill
- Listing asks git, so worktrees made by the skill or by hand show up too
- `linked_worktree_paths` reads git's own records instead, for access checks that must not start a process per clone
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from typing import TYPE_CHECKING

from lib.foundation.git import DEFAULT_TIMEOUT_SECONDS, GitError, git_ok, git_text, run_git

if TYPE_CHECKING:
    from collections.abc import Iterable

CLONES_HOME = Path.home() / "git"
WORKTREES_HOME = CLONES_HOME / "worktrees"
PREFERRED_BASE_BRANCH = "dev"
_NETWORK_TIMEOUT_SECONDS = 120
_CLONE_TIMEOUT_SECONDS = 600

_HOST = r"[A-Za-z0-9][A-Za-z0-9.-]*"
_USER = r"(?:[\w.~-]+@)?"
_REPOSITORY_URL = re.compile(
    rf"(?:https://{_USER}{_HOST}(?::\d+)?/|ssh://{_USER}{_HOST}(?::\d+)?/|{_USER}{_HOST}:)"
    r"(?:[\w.~-]+/)*(?P<name>[A-Za-z0-9][\w.-]*?)(?:\.git)?/?",
    re.ASCII,
)


class WorktreeError(GitError):
    """A worktree operation refused, with the reason. Other git failures surface as plain GitError."""


class WorktreeDirty(WorktreeError):
    """The worktree holds uncommitted or untracked changes, removing it needs `force`."""


class BranchNotMerged(WorktreeError):
    """The branch has commits no other branch holds, deleting it needs `force`."""


@dataclass(frozen=True)
class Worktree:
    """*branch* is None for a detached HEAD, *is_main* marks the clone itself."""

    path: str
    branch: str | None
    is_main: bool


@dataclass(frozen=True)
class WorktreeStatus:
    """*ahead*/*behind* count commits against the repository's base branch."""

    changed_files: int
    ahead: int
    behind: int


def _ssh_command() -> str:
    """Skip `/etc/ssh` configs: the service's user namespace maps root to nobody, ssh then rejects them."""
    user_config = Path.home() / ".ssh" / "config"
    return f"ssh -F {shlex.quote(str(user_config) if user_config.is_file() else os.devnull)}"


def _git(directory: Path, *args: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> str:
    """`git_text` that can reach remotes non-interactively."""
    env = {"GIT_SSH_COMMAND": os.environ.get("GIT_SSH_COMMAND", _ssh_command()), "GIT_TERMINAL_PROMPT": "0"}
    return git_text(directory, *args, timeout=timeout, env=env)


def is_clone(directory: Path) -> bool:
    """A repository's main checkout: it holds the `.git` folder its worktrees share."""
    return (directory / ".git").is_dir()


def list_worktrees(repository: Path) -> list[Worktree]:
    """The clone first, then its worktrees by path. Missing and prunable worktrees are skipped."""
    entries: list[dict[str, str]] = []
    for line in _git(repository, "worktree", "list", "--porcelain").splitlines():
        key, _, value = line.partition(" ")
        if key == "worktree":
            entries.append({"path": value})
        elif key in {"branch", "prunable"} and entries:
            entries[-1][key] = value.removeprefix("refs/heads/")
    main = repository.resolve()
    worktrees = []
    for entry in entries:
        path = Path(entry["path"]).resolve()
        if "prunable" not in entry and path.is_dir():
            worktrees.append(Worktree(path=str(path), branch=entry.get("branch"), is_main=path == main))
    return sorted(worktrees, key=lambda worktree: (not worktree.is_main, worktree.path))


def linked_worktree_paths(clone: Path) -> list[Path]:
    """The folders of the worktrees `list_worktrees` names besides *clone*, read from its git folder without starting git.

    - Each `.git/worktrees/<id>/gitdir` names the worktree's `.git` file, absolute or relative to its own folder
    - A removed worktree is left out, as is one without its `.git` file unless it is locked
    """
    paths = []
    for record in (clone / ".git" / "worktrees").glob("*/gitdir"):
        try:
            content = os.fsdecode(record.read_bytes()).rstrip()
        except OSError:  # git skips an unreadable record, also one removed meanwhile
            continue
        dot_git = (record.parent / content).resolve()
        is_kept = dot_git.exists() or (record.parent / "locked").exists()
        if dot_git.name == ".git" and dot_git.parent.is_dir() and is_kept:
            paths.append(dot_git.parent)
    return sorted(paths)


def _has_origin(repository: Path) -> bool:
    return "origin" in _git(repository, "remote").split()


def _ref_exists(repository: Path, ref: str) -> bool:
    return git_ok(repository, "rev-parse", "--verify", "--quiet", ref)


def branches(repository: Path) -> list[str]:
    """Local branches plus those only on `origin`, by name."""
    names = _git(repository, "for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes/origin").split()
    short = {name.removeprefix("refs/heads/").removeprefix("refs/remotes/origin/") for name in names}
    short.discard("HEAD")
    return sorted(short, key=str.casefold)


def default_branch(repository: Path) -> str | None:
    """Origin's symbolic default branch, falling back to the main checkout's branch."""
    try:
        return _git(repository, "symbolic-ref", "--short", "refs/remotes/origin/HEAD").strip().removeprefix("origin/")
    except GitError:
        pass
    try:
        return _git(repository, "symbolic-ref", "--short", "HEAD").strip()
    except GitError:
        return None


def default_base_branch(known: list[str], default: str | None) -> str | None:
    """`dev` when among the *known* `branches`, else *default* (`default_branch`), else the first known branch."""
    if PREFERRED_BASE_BRANCH in known:
        return PREFERRED_BASE_BRANCH
    return default or (known[0] if known else None)


def local_branch(repository: Path, name: str | None) -> str | None:
    """*name* when it is a local branch of *repository*, else None. Its worktrees share the refs, so one probe serves all."""
    return name if name and _ref_exists(repository, f"refs/heads/{name}") else None


def status(worktree: Path, base: str | None) -> WorktreeStatus:
    """Uncommitted files of *worktree* and its commits ahead of / behind the local branch *base* (`local_branch`), none without one."""
    changed_files = len(_git(worktree, "status", "--porcelain").splitlines())
    ahead = behind = 0
    if base:
        behind, ahead = map(int, _git(worktree, "rev-list", "--left-right", "--count", f"{base}...HEAD").split())
    return WorktreeStatus(changed_files=changed_files, ahead=ahead, behind=behind)


def branches_with_unmerged_work(repository: Path, branches: Iterable[tuple[str, str]]) -> set[str]:
    """The local ones of *branches* (each with its target) whose work the target lacks: commits, or uncommitted files of
    the worktree that has the branch checked out.

    Judged by what a merge would change, so work that landed as one squashed commit counts as merged. A branch that is
    gone holds nothing; one whose target is gone counts as unmerged.
    """
    refs = _git(repository, "for-each-ref", "--format=%(refname:lstrip=2) %(objectname)", "refs/heads")
    tips = dict(line.rsplit(" ", 1) for line in refs.splitlines())
    folders = {worktree.branch: Path(worktree.path) for worktree in list_worktrees(repository) if worktree.branch}
    unmerged = set()
    for branch, target in branches:
        if branch not in tips:
            continue
        if target not in tips or _holds_more(repository, tips[target], tips[branch]) or (
            branch in folders and _has_uncommitted_files(folders[branch])
        ):
            unmerged.add(branch)
    return unmerged


def _has_uncommitted_files(worktree: Path) -> bool:
    """Also when git cannot tell, e.g. for a folder freed meanwhile: work is rather shown once too often than missed."""
    try:
        return _git(worktree, "status", "--porcelain", "--untracked-files=normal") != ""
    except (GitError, UnicodeDecodeError):
        return True


def _holds_more(repository: Path, target: str, tip: str) -> bool:
    """`_would_change`, true when git cannot tell; such a failure is not remembered, the next call asks again."""
    try:
        return _would_change(repository, target, tip)
    except (GitError, OSError, subprocess.SubprocessError):
        return True


@lru_cache(maxsize=1024)
def _would_change(repository: Path, target: str, tip: str) -> bool:
    """Whether merging commit *tip* changes commit *target* or conflicts with it. Raises when git fails."""
    if git_ok(repository, "merge-base", "--is-ancestor", tip, target):
        return False
    # A conflict's file names are printed as they are, not always UTF-8
    merge = run_git(repository, "merge-tree", "--write-tree", target, tip, check=False, errors="replace")
    if merge.returncode == 1:  # a conflict; any other failure exits higher
        return True
    merge.check_returncode()
    return merge.stdout.strip() != _git(repository, "rev-parse", f"{target}^{{tree}}").strip()


def worktree_name(name: str) -> str:
    """The skill's slug: lowercase, non-alphanumerics to single hyphens, trimmed."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def factory_worktrees_folder(checkout: Path) -> Path:
    """Where the factory places a checkout's worktrees; the backend's own go to `WORKTREES_HOME`, also outside `~/git`."""
    return checkout.parent / "worktrees" / checkout.name


def default_worktree(repository: Path) -> Worktree:
    """Reuse or check out the default branch without fetching or changing another checkout."""
    branch = default_branch(repository)
    if not branch:
        raise WorktreeError("Cannot infer the repository's default branch")
    checkout = next((worktree for worktree in list_worktrees(repository) if worktree.branch == branch), None)
    if checkout:
        return checkout
    name = worktree_name(branch)
    if not name:
        raise WorktreeError(f"Invalid worktree name: {branch!r}")
    _git(repository, "check-ref-format", "--branch", branch)
    path = WORKTREES_HOME / repository.name / name
    if path.exists() or path.is_symlink():
        raise WorktreeError(f"Directory already exists: {path}")
    local = _ref_exists(repository, f"refs/heads/{branch}")
    if not local and not _ref_exists(repository, f"refs/remotes/origin/{branch}"):
        raise WorktreeError(f"Unknown default branch: {branch}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorktreeError(str(exc)) from exc
    if local:
        _git(repository, "worktree", "add", str(path), branch)
    else:
        _git(repository, "worktree", "add", "--track", "-b", branch, str(path), f"refs/remotes/origin/{branch}")
    return Worktree(path=str(path.resolve()), branch=branch, is_main=False)


def _update_base(repository: Path, base: str) -> None:
    """Fetch, then fast-forward the local *base* branch to `origin/<base>` wherever it lives."""
    _git(repository, "fetch", "--all", "--prune", timeout=_NETWORK_TIMEOUT_SECONDS)
    if not _ref_exists(repository, f"refs/remotes/origin/{base}"):
        return
    checkout = next((worktree for worktree in list_worktrees(repository) if worktree.branch == base), None)
    if checkout:
        _git(Path(checkout.path), "merge", "--ff-only", f"origin/{base}")
    else:
        _git(repository, "fetch", "origin", f"{base}:{base}", timeout=_NETWORK_TIMEOUT_SECONDS)


def create_worktree(repository: Path, name: str, base: str) -> Worktree:
    """Pull *base*, then branch `<name>` off it into `~/git/worktrees/<repository>/<name>`.

    - *name* is slugged like the skill does, branch and folder share it
    - An existing branch or folder is refused, never reused
    """
    branch = worktree_name(name)
    if not branch:
        raise WorktreeError(f"Invalid worktree name: {name!r}")
    _git(repository, "check-ref-format", "--branch", branch)
    path = WORKTREES_HOME / repository.name / branch
    if _ref_exists(repository, f"refs/heads/{branch}"):
        raise WorktreeError(f"Branch already exists: {branch}")
    if path.exists():
        raise WorktreeError(f"Directory already exists: {path}")
    if _has_origin(repository):
        _update_base(repository, base)
    if not _ref_exists(repository, f"refs/heads/{base}"):
        raise WorktreeError(f"Unknown base branch: {base}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _git(repository, "worktree", "add", "-b", branch, str(path), base)
    return Worktree(path=str(path.resolve()), branch=branch, is_main=False)


def remove_worktree(repository: Path, path: str, *, force: bool = False) -> None:
    """Remove a linked worktree, keeping its branch. Raises WorktreeDirty when changes would be lost."""
    target = Path(path).resolve()
    worktree = next((worktree for worktree in list_worktrees(repository) if Path(worktree.path) == target), None)
    if worktree is None:
        raise WorktreeError(f"Not a worktree of {repository.name}: {path}")
    if worktree.is_main:
        raise WorktreeError("The clone itself cannot be removed")
    try:
        _git(repository, "worktree", "remove", *(["--force"] if force else []), worktree.path)
    except GitError as exc:
        if "contains modified or untracked files" in str(exc):
            raise WorktreeDirty(str(exc)) from exc
        raise


def delete_branch(repository: Path, branch: str, *, force: bool = False) -> None:
    """Delete a local branch, never the remote one. Raises BranchNotMerged when commits would be lost."""
    try:
        _git(repository, "branch", "-D" if force else "-d", "--", branch)
    except GitError as exc:
        if "not fully merged" in str(exc):
            raise BranchNotMerged(str(exc)) from exc
        raise


def clone_repository(url: str) -> Path:
    """Clone an https or ssh repository *url* into `~/git/<repository>`.

    - Accepts `https://host/owner/repo(.git)`, `ssh://git@host/owner/repo(.git)` and `git@host:owner/repo(.git)`
    - An existing folder is refused, never reused
    - A failed or timed out clone leaves no folder behind
    """
    url = url.strip()
    match = _REPOSITORY_URL.fullmatch(url)
    if match is None:
        raise WorktreeError(f"Not an https or ssh git repository link: {url!r}")
    target = CLONES_HOME / match["name"]
    if target.exists():
        raise WorktreeError(f"Directory already exists: {target}")
    CLONES_HOME.mkdir(parents=True, exist_ok=True)
    try:
        _git(CLONES_HOME, "clone", "--", url, match["name"], timeout=_CLONE_TIMEOUT_SECONDS)
    except GitError:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return target.resolve()
