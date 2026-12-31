"""Uncommitted changes of a folder in a git repository: the changed files, their patches, line counts and full texts."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
from typing import Literal, NamedTuple

from lib.foundation.git import GitError, git_text, repository_top, run_git

MAX_DIFF_BYTES = 1_000_000

ChangeStatus = Literal["modified", "added", "deleted", "renamed", "untracked", "conflict"]
_CONFLICT_PAIRS = frozenset({"DD", "AU", "UD", "UA", "DU", "AA", "UU"})


@dataclass(frozen=True)
class ChangedFile:
    """A changed file, its path relative to the inspected directory. *original_path* is set for renames."""

    path: str
    status: ChangeStatus
    original_path: str | None = None


class FilePatch(NamedTuple):
    status: ChangeStatus
    patch: str


class LineCounts(NamedTuple):
    added: int
    removed: int


class FileContents(NamedTuple):
    head: str
    working: str


class Checkout(NamedTuple):
    """The top of a work tree and its HEAD commit, empty before the first commit."""

    top: Path
    head: str


class _StatusEntry(NamedTuple):
    """One entry of `git status`, its paths relative to the repository's top."""

    path: str
    pair: str
    original_path: str | None


def _classify(pair: str) -> ChangeStatus:
    if pair == "??":
        return "untracked"
    if pair in _CONFLICT_PAIRS or "U" in pair:
        return "conflict"
    if "D" in pair:
        return "deleted"
    if "R" in pair or "C" in pair:
        return "renamed"
    if "A" in pair:
        return "added"
    return "modified"


def _parse_porcelain(output: str) -> list[_StatusEntry]:
    """The entries in the output of `git status --porcelain=v1 -z`."""
    records = output.split("\0")
    entries: list[_StatusEntry] = []
    index = 0
    while index < len(records):
        record = records[index]
        index += 1
        if len(record) < 4 or record[2] != " ":
            continue
        pair, path = record[:2], record[3:]
        original = None
        if pair[0] in "RC" or pair[1] in "RC":
            original = records[index] or None
            index += 1
        entries.append(_StatusEntry(path, pair, original))
    return entries


def _relative_to(directory: Path, path: Path) -> str:
    return (path.relative_to(directory) if path.is_relative_to(directory) else path).as_posix()


def checkout_of(directory: Path) -> Checkout | None:
    """The work tree that holds *directory*, and its HEAD commit, None outside one."""
    try:
        answer = run_git(directory, "rev-parse", "--show-toplevel", "--verify", "--quiet", "HEAD", check=False)
    except (subprocess.TimeoutExpired, OSError):
        return None
    printed = answer.stdout.removesuffix("\n")
    if not printed:
        return None
    # Without a commit git prints the top and then fails on HEAD
    top, head = printed.rsplit("\n", 1) if answer.returncode == 0 else (printed, "")
    return Checkout(Path(top), head)


def changed_files(directory: Path, only: str | None = None, repository: Path | None = None) -> list[ChangedFile] | None:
    """Changed files at or below *directory*, None when it is not inside a git repository.

    - *only* limits the answer to one file below *directory*, but shows a staged rename as an added file
    - *repository* is the top of *directory*'s repository, looked up when not given
    """
    repository = repository or repository_top(directory)
    if repository is None:
        return None
    pathspec = ["--", str(directory / only)] if only else []
    output = git_text(repository, "--literal-pathspecs", "status", "--porcelain=v1", "-z", "--untracked-files=all", *pathspec)
    files = []
    for path, pair, original in _parse_porcelain(output):
        if not (repository / path).is_relative_to(directory):
            continue
        files.append(ChangedFile(
            path=(repository / path).relative_to(directory).as_posix(),
            status=_classify(pair),
            original_path=_relative_to(directory, repository / original) if original else None,
        ))
    return sorted(files, key=lambda file: file.path.lower())


def _added_file_patch(path: str, content: str) -> str:
    lines = content.split("\n")
    has_trailing_newline = content.endswith("\n")
    if has_trailing_newline:
        lines.pop()
    body = "\n".join(f"+{line}" for line in lines)
    marker = "" if has_trailing_newline or not lines else "\n\\ No newline at end of file"
    return "\n".join([
        f"diff --git a/{path} b/{path}",
        "new file mode 100644",
        "--- /dev/null",
        f"+++ b/{path}",
        f"@@ -0,0 +1,{len(lines)} @@",
        f"{body}{marker}",
    ])


def _find_change(directory: Path, relative_path: str, repository: Path | None = None) -> ChangedFile | None:
    """The change of one file, None when it is unchanged or outside a repository."""
    repository = repository or repository_top(directory)
    if repository is None:
        return None
    change = next(iter(changed_files(directory, relative_path, repository) or []), None)
    if change is None or change.status != "added":
        return change
    # Only the whole status tells whether an added file is the new side of a staged rename
    return next((file for file in changed_files(directory, repository=repository) or [] if file.path == relative_path), None)


def _read_text_candidate(target: Path) -> bytes | None:
    """The content of *target*, None when it is unreadable, too large or binary."""
    try:
        if target.stat().st_size > MAX_DIFF_BYTES:
            return None
        content = target.read_bytes()
    except OSError:
        return None
    return None if b"\0" in content else content


def file_patch(directory: Path, relative_path: str) -> FilePatch | None:
    """Unified patch of one changed file against HEAD, None when it is unchanged, binary or too large."""
    change = _find_change(directory, relative_path)
    if change is None:
        return None
    target = directory / relative_path
    if change.status == "untracked" or (change.status == "added" and not head_commit(directory)):
        content = _read_text_candidate(target)
        if content is None:
            return None
        return FilePatch(change.status, _added_file_patch(relative_path, content.decode("utf-8", errors="replace")))
    paths = [change.original_path, relative_path] if change.original_path else [relative_path]
    try:
        patch = git_text(
            directory, "diff", "--no-color", "--no-ext-diff", "--relative", "--unified=3", "HEAD", "--", *paths,
            errors="replace",
        )
    except GitError:
        return None
    if "\n@@ " not in patch or len(patch) > MAX_DIFF_BYTES:
        return None
    return FilePatch(change.status, patch)


def head_commit(directory: Path) -> str:
    """Commit id of HEAD, empty when the repository has no commit yet."""
    try:
        return git_text(directory, "rev-parse", "--verify", "HEAD").strip()
    except GitError:
        return ""


def file_stamp(directory: Path, relative_path: str, head: str) -> str:
    """A fingerprint that changes when the file is written or *head*, the commit it is compared with, is another."""
    try:
        stat = (directory / relative_path).stat()
    except OSError:
        return head
    return f"{head}-{stat.st_mtime_ns}-{stat.st_size}"


def _parse_numstat(output: str) -> dict[str, LineCounts]:
    """The counts by path in the output of `git diff --numstat -z`, without binary files."""
    records = output.split("\0")
    counts: dict[str, LineCounts] = {}
    index = 0
    while index < len(records):
        parts = records[index].split("\t", 2)
        index += 1
        if len(parts) != 3:
            continue
        added, removed, path = parts
        if not path:  # rename: the next two records are the old and the new path
            path = records[index + 1] if index + 1 < len(records) else ""
            index += 2
        if added.isdigit() and removed.isdigit():
            counts[path] = LineCounts(int(added), int(removed))
    return counts


def _new_file_line_counts(target: Path) -> LineCounts | None:
    """The counts of a new file, None when it is unreadable, too large or binary."""
    content = _read_text_candidate(target)
    if content is None:
        return None
    has_unterminated_line = bool(content) and not content.endswith(b"\n")
    return LineCounts(added=content.count(b"\n") + has_unterminated_line, removed=0)


def line_counts(directory: Path, files: list[ChangedFile], head: str) -> dict[str, LineCounts]:
    """The counts against HEAD by path, without files that have no text diff. *head* is the directory's `head_commit`."""
    tracked: dict[str, LineCounts] = {}
    if head:
        with contextlib.suppress(GitError):
            output = git_text(directory, "diff", "--numstat", "-z", "--no-color", "--no-ext-diff", "--relative", "HEAD")
            tracked = _parse_numstat(output)
    counts: dict[str, LineCounts] = {}
    for file in files:
        is_new = file.status == "untracked" or (file.status == "added" and not head)
        count = _new_file_line_counts(directory / file.path) if is_new else tracked.get(file.path)
        if count is not None:
            counts[file.path] = count
    return counts


class UnsupportedDiffContent(ValueError):
    """The file cannot be compared as text: outside the folder, deleted, binary, too large or not UTF-8."""


_HEAD_UNREADABLE = "Could not read the HEAD version"


def _head_blob(repository: Path, repository_path: str) -> bytes:
    """Bytes of *repository_path* at HEAD, empty when there is no HEAD or no such path in it."""
    spec = f"HEAD:{repository_path}"
    env = {"GIT_EXTERNAL_DIFF": "", "GIT_LITERAL_PATHSPECS": "1"}
    try:
        probe = run_git(repository, "--no-pager", "cat-file", "-s", spec, check=False, env=env)
        if probe.returncode:
            return b""
        if int(probe.stdout.strip()) <= MAX_DIFF_BYTES:
            return run_git(repository, "--no-pager", "cat-file", "blob", spec, text=False, env=env).stdout
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        raise UnsupportedDiffContent(_HEAD_UNREADABLE) from exc
    raise UnsupportedDiffContent("File is too large for a native diff")


def _decode(data: bytes) -> str:
    if b"\0" in data:
        raise UnsupportedDiffContent("Binary files cannot be diffed natively")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnsupportedDiffContent("File is not valid UTF-8") from exc


def _checked_target(directory: Path, relative_path: str) -> Path:
    """*relative_path* below the resolved *directory*. Refused when it leaves it or passes through a symlink."""
    if not relative_path or "\0" in relative_path or Path(relative_path).is_absolute():
        raise UnsupportedDiffContent("Invalid path")
    lexical = Path(os.path.normpath(directory / relative_path))
    if not lexical.is_relative_to(directory) or lexical == directory:
        raise UnsupportedDiffContent("Path is outside the mount")
    if lexical.resolve() != lexical:
        raise UnsupportedDiffContent("Symlinked paths are not supported")
    return lexical


def _head_baseline(repository: Path, directory: Path, target: Path) -> str:
    """HEAD text of *target*, empty for an untracked file, that of the original path for a staged rename."""
    try:
        change = _find_change(directory, target.relative_to(directory).as_posix(), repository)
    except (GitError, ValueError) as exc:
        # ValueError: git's answer holds a path that is not UTF-8
        raise UnsupportedDiffContent(_HEAD_UNREADABLE) from exc
    if change is not None and change.status == "untracked":
        return ""
    if change is not None and change.original_path:
        target = Path(os.path.normpath(directory / change.original_path))
        if not target.is_relative_to(directory):
            raise UnsupportedDiffContent("Original path is outside the mount")
        if not target.is_relative_to(repository):
            raise UnsupportedDiffContent(_HEAD_UNREADABLE)
    return _decode(_head_blob(repository, target.relative_to(repository).as_posix()))


def file_contents(directory: Path, relative_path: str) -> FileContents:
    """The text of one file below *directory* at HEAD and now. UnsupportedDiffContent when there is no text to show.

    The HEAD text is empty when the file is new there, and that of the original path for a staged rename.
    """
    directory = directory.resolve()
    target = _checked_target(directory, relative_path)
    try:
        if not target.is_file():
            raise UnsupportedDiffContent("Not an existing regular file")
        if target.stat().st_size > MAX_DIFF_BYTES:
            raise UnsupportedDiffContent("File is too large for a native diff")
        content = _decode(target.read_bytes())
    except OSError as exc:
        raise UnsupportedDiffContent(str(exc)) from exc
    repository = repository_top(directory)
    if repository is None:
        return FileContents("", content)
    repository = repository.resolve()
    if not target.is_relative_to(repository):
        return FileContents("", content)
    return FileContents(_head_baseline(repository, directory, target), content)
