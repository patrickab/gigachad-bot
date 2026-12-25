"""A factory task's code and diff, computed from the repo's refs instead of the core's worktree folder.

- Consumes the core's `TaskView` (`repo`, `branch`, `settings.branch`, `merged`) as `FactoryTaskRef`, and `git` in the
  repo's checkout. The factory reuses worktree folders, so the only folder ever read is the one `git worktree list`
  shows on the task's branch now
- Provides `task_head` (the commit or tree of the task's code now), `task_diff` (`TaskDiff` against the base its caller got
  from the factory, which alone knows a stacked task's; else against where it branched), `require_diffable` (its refusals)
  and `export_task_code` (the head's files as plain files in a new folder). `TaskCodeUnavailable` when the code is gone
  or the task has no target yet
- A diff over `MAX_PATCH_CHARS` leaves out whole files and names them in `TaskDiff.omitted`
- Never writes into the worktree: its snapshot is staged in a scratch copy of the folder's index
- Blocking git: async callers use `asyncio.to_thread`
"""

from dataclasses import dataclass
import io
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from lib.git import GitError, git_text, run_git
from lib.git_worktree import list_worktrees

MAX_PATCH_CHARS = 1_000_000
LOCKFILE_NAMES = ("uv.lock", "package-lock.json", "bun.lock", "bun.lockb")
SHORT_ID_LENGTH = 8
_FILE_SECTION_START = re.compile(r"^(?=diff --git )", re.MULTILINE)


@dataclass(frozen=True)
class FactoryTaskRef:
    """What locates a task's code. `target` is the branch it merges into, None until the task started."""

    id: str
    repo: str
    branch: str
    target: str | None
    merged: str | None


class TaskCodeUnavailable(LookupError):
    """The task's code or its base cannot be found any more (or yet)."""


class FileCounts(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    added: int
    removed: int


class OmittedFile(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    status: Literal["modified", "added", "deleted"]


class TaskDiff(BaseModel):
    """*files* are all changed files, *omitted* those of them that `diff` leaves out to stay within its size limit."""

    model_config = ConfigDict(frozen=True)

    base: str
    diff: str
    files: list[FileCounts]
    omitted: list[OmittedFile] = Field(default_factory=list)


def _has_ref(repo: Path, ref: str) -> bool:
    return run_git(repo, "rev-parse", "--verify", "--quiet", ref, check=False).returncode == 0


def _task_worktree(task: FactoryTaskRef) -> Path | None:
    """The worktree of the repo that has the task's branch checked out."""
    worktrees = list_worktrees(Path(task.repo))
    return next((Path(worktree.path) for worktree in worktrees if worktree.branch == task.branch), None)


def _nested_repositories(folder: Path) -> list[str]:
    """Untracked folders of *folder* that are git repositories of their own."""
    untracked = git_text(folder, "ls-files", "--others", "--exclude-standard", "--directory", "-z").split("\0")
    return [path for path in untracked if path.endswith("/") and (folder / path / ".git").exists()]


def _snapshot_tree(folder: Path) -> str:
    """Tree of *folder*'s tracked and untracked files, staged in a scratch copy of its index."""
    index = Path(git_text(folder, "rev-parse", "--path-format=absolute", "--git-path", "index").strip())
    excluded = [f":(exclude){path}" for path in _nested_repositories(folder)]
    with tempfile.TemporaryDirectory(prefix="factory-task-index-") as scratch:
        scratch_index = Path(scratch) / "index"
        if index.exists():
            shutil.copy2(index, scratch_index)
        env = {"GIT_INDEX_FILE": str(scratch_index)}
        git_text(folder, "add", "-A", "--", ".", *excluded, env=env, timeout=None)
        return git_text(folder, "write-tree", env=env).strip()


def task_head(task: FactoryTaskRef) -> str:
    """Commit or tree id of the task's code now."""
    if task.merged:
        return task.merged
    worktree = _task_worktree(task)
    if worktree is not None:
        return _snapshot_tree(worktree)
    branch_ref = f"refs/heads/{task.branch}"
    if _has_ref(Path(task.repo), branch_ref):
        return git_text(Path(task.repo), "rev-parse", branch_ref).strip()
    raise TaskCodeUnavailable(f"Branch {task.branch} of task {task.id[:SHORT_ID_LENGTH]} is gone")


def _target_ref(task: FactoryTaskRef) -> str:
    if task.target is None:
        raise TaskCodeUnavailable(f"Task {task.id[:SHORT_ID_LENGTH]} has not started yet: it has no target branch")
    target_ref = f"refs/heads/{task.target}"
    if not _has_ref(Path(task.repo), target_ref):
        raise TaskCodeUnavailable(f"Target branch {task.target} of task {task.id[:SHORT_ID_LENGTH]} is gone")
    return target_ref


def require_diffable(task: FactoryTaskRef) -> None:
    """Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit."""
    if task.merged:
        return
    _target_ref(task)
    if _has_ref(Path(task.repo), f"refs/heads/{task.branch}"):
        return
    # A worktree can stand on a branch without a commit (unborn) or whose ref was deleted under it
    problem = "is gone" if _task_worktree(task) is None else "has no commit"
    raise TaskCodeUnavailable(f"Branch {task.branch} of task {task.id[:SHORT_ID_LENGTH]} {problem}")


def _base_and_head(task: FactoryTaskRef, factory_base: str | None) -> tuple[str, str]:
    repo = Path(task.repo)
    if task.merged:
        return git_text(repo, "rev-parse", f"{task.merged}^").strip(), task.merged
    require_diffable(task)
    base = factory_base or git_text(repo, "merge-base", f"refs/heads/{task.branch}", _target_ref(task)).strip()
    return base, task_head(task)


def _file_counts(repo: Path, base: str, head: str) -> list[FileCounts]:
    numstat = git_text(repo, "diff", "--no-renames", "--no-ext-diff", "--numstat", "-z", base, head)
    files = []
    for record in numstat.split("\0"):
        if not record:
            continue
        added, removed, path = record.split("\t", 2)
        is_binary = added == "-"
        files.append(FileCounts(path=path, added=0 if is_binary else int(added), removed=0 if is_binary else int(removed)))
    return files


def _patch(repo: Path, base: str, head: str, pathspecs: list[str]) -> str:
    # Git quotes non-ASCII paths by default, which would not match the plain paths of `_file_counts`
    return git_text(
        repo, "-c", "core.quotePath=false", "diff", "--no-color", "--no-ext-diff", "--no-renames",
        "--src-prefix=a/", "--dst-prefix=b/", base, head, "--", *pathspecs, timeout=None, errors="replace",
    )


<<<<<<< 7abb0ca97e66861c0fe322ae7eaa724ebb9f1d1c
def _file_sections(patch: str) -> dict[str, str]:
    """The patch's text per file, by its `diff --git` line. A file replaced by a symlink has two sections under one line."""
    sections: dict[str, str] = {}
    for section in filter(None, _FILE_SECTION_START.split(patch)):
        header = section.split("\n", 1)[0]
        sections[header] = sections.get(header, "") + section
    return sections


def _sections_within_limit(sections: dict[str, str]) -> dict[str, str]:
    """The sections that fit into `MAX_PATCH_CHARS` together, taken in order: one that does not fit is skipped."""
    fitting: dict[str, str] = {}
    size = 0
    for header, section in sections.items():
        if size + len(section) <= MAX_PATCH_CHARS:
            fitting[header] = section
            size += len(section)
    return fitting


def _files_without_section(repo: Path, base: str, head: str, sections: dict[str, str]) -> list[OmittedFile]:
    """Changed files *sections* does not hold, among them any whose name git quotes: no reader finds its section either."""
    records = git_text(repo, "diff", "--no-renames", "--no-ext-diff", "--name-status", "-z", base, head).split("\0")
    status_by_letter = {"A": "added", "D": "deleted"}
    return [
        OmittedFile(path=path, status=status_by_letter.get(letter, "modified"))
        for letter, path in zip(records[::2], records[1::2], strict=False)
        if f"diff --git a/{path} b/{path}" not in sections
    ]


def task_diff(task: FactoryTaskRef) -> TaskDiff:
    """The task's code against where it branched off its target, lockfiles last. A diff over the limit leaves out whole files."""
=======
def task_diff(task: FactoryTaskRef, factory_base: str | None = None) -> TaskDiff:
    """The task's code against its base, lockfiles last.

    factory_base : str | None
        str -> the commit the factory diffs an unmerged task against; a merged task ignores it
        None -> where the task's branch left its target
    """
>>>>>>> cc1da16fef5ab2ff1b9f3251efc6d5b0b6f0a7f7
    repo = Path(task.repo)
    base, head = _base_and_head(task, factory_base)
    files = _file_counts(repo, base, head)
    lockfile_pathspecs = [f":(glob)**/{name}" for name in LOCKFILE_NAMES]
    source_pathspecs = [".", *(f":(exclude,glob)**/{name}" for name in LOCKFILE_NAMES)]
    patch = _patch(repo, base, head, source_pathspecs) + _patch(repo, base, head, lockfile_pathspecs)
    if len(patch) <= MAX_PATCH_CHARS:
        return TaskDiff(base=base, diff=patch, files=files)
    shown = _sections_within_limit(_file_sections(patch))
    return TaskDiff(base=base, diff="".join(shown.values()), files=files, omitted=_files_without_section(repo, base, head, shown))


def export_task_code(task: FactoryTaskRef, destination: Path) -> None:
    """Write the files of the task's head into *destination*, which must not exist yet."""
    if destination.exists():
        raise FileExistsError(f"Export destination {destination} exists already")
    head = task_head(task)
    archive = run_git(Path(task.repo), "archive", "--format=tar", head, text=False, check=False, timeout=None)
    if archive.returncode != 0:
        raise GitError(archive.stderr.decode(errors="replace").strip())
    destination.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as code:
        code.extractall(destination, filter="data")
