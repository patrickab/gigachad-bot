"""A factory task's code: its diff, its files and the folder that holds it, read from the repository with blocking git."""

from __future__ import annotations

from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
import io
from pathlib import Path
import re
import tarfile
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from lib.foundation.git import GitError, git_text, run_git, snapshot_tree
from lib.foundation.git_worktree import list_worktrees

if TYPE_CHECKING:
    from collections.abc import Callable

MAX_PATCH_CHARS = 1_000_000
LOCKFILE_NAMES = ("uv.lock", "package-lock.json", "bun.lock", "bun.lockb")
SHORT_ID_LENGTH = 8
_FILE_SECTION_START = re.compile(r"^(?=diff --git )", re.MULTILINE)


@dataclass(frozen=True)
class FactoryTaskRef:
    """What locates a task's code."""

    id: str
    repo: str
    branch: str
    target: str | None  # the branch it merges into, None until the task started
    merged: str | None  # the commit it landed as


class TaskCodeUnavailable(LookupError):
    """The task's code or its base cannot be found any more (or yet)."""


class FileCounts(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    added: int
    removed: int


# What a diff starts from: where the branch left its target, or the commit its task or workspace started on.
type DiffStart = Literal["target", "session"]
type FileStatus = Literal["modified", "added", "deleted"]


class OmittedFile(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    status: FileStatus


class TaskDiff(BaseModel):
    """*files* are all changed files, *omitted* those that `diff` leaves out to stay within its size limit."""

    model_config = ConfigDict(frozen=True)

    base: str
    diff: str
    files: list[FileCounts]
    omitted: list[OmittedFile] = Field(default_factory=list)


def _all_resolve(repo: Path, *revisions: str) -> bool:
    # The trailing `--` keeps git from taking a missing revision for a file of that name.
    return run_git(repo, "rev-parse", *revisions, "--", check=False).returncode == 0


def _submit[Result](executor: Executor, call: Callable[..., Result], *args: object) -> Future[Result]:
    # In the caller's context, so the performance records of its git commands stay in the request's trace.
    context = copy_context()
    return executor.submit(lambda: context.run(call, *args))


def _task_worktree(task: FactoryTaskRef) -> Path | None:
    # The factory reuses worktree folders, so only git tells which one stands on the task's branch now.
    worktrees = list_worktrees(Path(task.repo))
    return next((Path(worktree.path) for worktree in worktrees if worktree.branch == task.branch), None)


def task_folder(task: FactoryTaskRef) -> Path:
    """The folder that holds the task's code now: its worktree, or the repository's checkout once it merged."""
    if task.merged:
        return Path(task.repo)
    folder = _task_worktree(task)
    if folder is None:
        raise TaskCodeUnavailable("The task's work folder is gone")
    return folder


def task_head(task: FactoryTaskRef) -> str:
    """Commit or tree id of the task's code now, uncommitted work included."""
    if task.merged:
        return task.merged
    worktree = _task_worktree(task)
    if worktree is not None:
        return snapshot_tree(worktree)
    branch_ref = f"refs/heads/{task.branch}"
    if _all_resolve(Path(task.repo), branch_ref):
        return git_text(Path(task.repo), "rev-parse", branch_ref).strip()
    raise TaskCodeUnavailable(f"Branch {task.branch} of task {task.id[:SHORT_ID_LENGTH]} is gone")


def _target_ref(task: FactoryTaskRef) -> str:
    if task.target is None:
        raise TaskCodeUnavailable(f"Task {task.id[:SHORT_ID_LENGTH]} has not started yet: it has no target branch")
    return f"refs/heads/{task.target}"


def require_diffable(task: FactoryTaskRef) -> None:
    """Raise `TaskCodeUnavailable` unless the task is merged, or has a target and a branch with a commit."""
    if task.merged:
        return
    repo = Path(task.repo)
    target_ref = _target_ref(task)
    if _all_resolve(repo, target_ref, f"refs/heads/{task.branch}"):
        return
    if not _all_resolve(repo, target_ref):
        raise TaskCodeUnavailable(f"Target branch {task.target} of task {task.id[:SHORT_ID_LENGTH]} is gone")
    # A worktree can stand on a branch without a commit, or whose ref was deleted under it.
    problem = "is gone" if _task_worktree(task) is None else "has no commit"
    raise TaskCodeUnavailable(f"Branch {task.branch} of task {task.id[:SHORT_ID_LENGTH]} {problem}")


def _unmerged_base(task: FactoryTaskRef, factory_base: str | None) -> str:
    """The commit an unmerged task's diff starts from; raises unless the task is diffable."""
    repo = Path(task.repo)
    target_ref, branch_ref = _target_ref(task), f"refs/heads/{task.branch}"
    # The one git command of each case fails for a missing ref too, so only a failure asks what is missing.
    if not factory_base:
        try:
            return git_text(repo, "merge-base", branch_ref, target_ref).strip()
        except GitError:
            require_diffable(task)
            raise
    if _all_resolve(repo, target_ref, branch_ref, f"{factory_base}^{{commit}}"):
        return factory_base
    require_diffable(task)
    raise TaskCodeUnavailable(f"The commit {factory_base[:SHORT_ID_LENGTH]} this work started on is gone")


def _base_and_head(task: FactoryTaskRef, factory_base: str | None) -> tuple[str, str]:
    if task.merged:
        return git_text(Path(task.repo), "rev-parse", f"{task.merged}^").strip(), task.merged
    with ThreadPoolExecutor(max_workers=1) as executor:
        head = _submit(executor, task_head, task)
        # Asked before the head's result, so that its error wins.
        base = _unmerged_base(task, factory_base)
        return base, head.result()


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
    # Git quotes non-ASCII paths by default, which would not match the plain paths of `_file_counts`.
    return git_text(
        repo, "-c", "core.quotePath=false", "diff", "--no-color", "--no-ext-diff", "--no-renames",
        "--src-prefix=a/", "--dst-prefix=b/", base, head, "--", *pathspecs, timeout=None, errors="replace",
    )


def _file_sections(patch: str) -> dict[str, str]:
    """The patch's text per file, by its `diff --git` line. A file replaced by a symlink has two sections under one line."""
    sections: dict[str, str] = {}
    for section in filter(None, _FILE_SECTION_START.split(patch)):
        header = section.split("\n", 1)[0]
        sections[header] = sections.get(header, "") + section
    return sections


def _sections_within_limit(sections: dict[str, str]) -> dict[str, str]:
    """The sections that fit into `MAX_PATCH_CHARS` together; one that does not fit is skipped."""
    fitting: dict[str, str] = {}
    size = 0
    for header, section in sections.items():
        if size + len(section) <= MAX_PATCH_CHARS:
            fitting[header] = section
            size += len(section)
    return fitting


def _files_without_section(repo: Path, base: str, head: str, sections: dict[str, str]) -> list[OmittedFile]:
    # A file whose name git quotes counts as left out too: no reader finds its section.
    records = git_text(repo, "diff", "--no-renames", "--no-ext-diff", "--name-status", "-z", base, head).split("\0")
    status_by_letter: dict[str, FileStatus] = {"A": "added", "D": "deleted"}
    return [
        OmittedFile(path=path, status=status_by_letter.get(letter, "modified"))
        for letter, path in zip(records[::2], records[1::2], strict=False)
        if f"diff --git a/{path} b/{path}" not in sections
    ]


def task_diff(task: FactoryTaskRef, factory_base: str | None = None) -> TaskDiff:
    """The task's code against its base, lockfiles last; a diff over `MAX_PATCH_CHARS` leaves out whole files.

    factory_base : str | None
        str -> the commit the factory diffs an unmerged task against; a merged task ignores it
        None -> where the task's branch left its target
    """
    repo = Path(task.repo)
    base, head = _base_and_head(task, factory_base)
    lockfile_pathspecs = [f":(glob)**/{name}" for name in LOCKFILE_NAMES]
    source_pathspecs = [".", *(f":(exclude,glob)**/{name}" for name in LOCKFILE_NAMES)]
    with ThreadPoolExecutor(max_workers=2) as executor:
        source_patch = _submit(executor, _patch, repo, base, head, source_pathspecs)
        lockfile_patch = _submit(executor, _patch, repo, base, head, lockfile_pathspecs)
        files = _file_counts(repo, base, head)
        patch = source_patch.result() + lockfile_patch.result()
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
