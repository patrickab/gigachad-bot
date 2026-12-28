"""Merges two edits of the same text, and settles what a file write stores when the file changed meanwhile."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile

_MERGE_SECONDS = 10
# `git merge-file` exits with the number of conflicts up to this one, a higher status is a failure.
_MOST_CONFLICTS = 127
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
# One JSON document each, which a merge by lines can break.
_UNMERGEABLE_SUFFIXES = (".canvas", ".ipynb")


class TextMergeError(RuntimeError):
    """`git` is missing or `git merge-file` failed."""


class TextMergeConflict(Exception):
    """Both sides changed the same lines, or a file that is never merged."""


def text_over(name: str, content: str, base: str | None, stored: str | None) -> str:
    """The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*.

    Changes *stored* got since *base* are merged in, TextMergeConflict when they touch those of *content* or when the file
    is a canvas or notebook, which is never merged. Without *base* or *stored* it is *content*.
    """
    if base is None or stored is None or stored in (base, content):
        return content
    if name.lower().endswith(_UNMERGEABLE_SUFFIXES):
        raise TextMergeConflict(f"{name} changed and cannot be merged")
    return merge_separate(base, content, stored)


def is_same_text(one: str, other: str) -> bool:
    """Whether both texts have the same lines. A missing final newline does not count."""
    return _with_final_newline(one) == _with_final_newline(other)


def merge_theirs(base: str, ours: str, theirs: str) -> str:
    """Merge *ours* and *theirs* edits of *base*. Where both changed a line or inserted at one place, *ours* is dropped.

    A final newline gained or lost is no edit: a non-empty result ends with one.
    """
    merged, conflicts = _merge_file(base, ours, theirs)
    return _merge_lines(base, ours, theirs) if conflicts else merged


def merge_separate(base: str, ours: str, theirs: str) -> str:
    """Merge *ours* and *theirs* edits of *base*, TextMergeConflict when they change the same or neighbouring lines.

    The final newline is no part of that: it is there or missing as in *ours* if that changed it, else as in *theirs*.
    """
    merged, conflicts = _merge_file(base, ours, theirs)
    if conflicts:
        raise TextMergeConflict("Both sides changed the same lines")
    newline_side = theirs if ours.endswith("\n") == base.endswith("\n") else ours
    return merged if newline_side.endswith("\n") else merged.removesuffix("\n")


def _lines(text: str) -> list[str]:
    # Not `splitlines`, which also splits where git sees no line end.
    return [f"{line}\n" for line in _with_final_newline(text).split("\n")[:-1]]


def _changed_lines(base: list[str], text: list[str]) -> list[tuple[int, int, list[str]]]:
    """The changes from *base* to *text*, each as start and end index in *base* and the lines that replace that range."""
    options = ["--unified=0", "--inter-hunk-context=0", "--no-color", "--no-ext-diff", "--no-textconv", "--text"]
    command = ["git", "diff", "--no-index", *options]
    diff = _run_git(command, {"base": "".join(base), "text": "".join(text)}, highest_success_status=1)
    hunks = diff.stdout.decode("utf-8", "replace")
    changes = []
    for start, count, first, length in _HUNK.findall(hunks):
        counts = [int(number or 1) for number in (count, length)]
        # A side without lines names the line before the change.
        begin, from_line = (int(at) - (size > 0) for at, size in zip((start, first), counts, strict=True))
        changes.append((begin, begin + counts[0], text[from_line : from_line + counts[1]]))
    return changes


def _merge_lines(base: str, ours: str, theirs: str) -> str:
    """*base* with all changes of *theirs*, and those of *ours* that share no line and no place of insertion with them."""
    lines, our_lines, their_lines = (_lines(text) for text in (base, ours, theirs))
    changes = _changed_lines(lines, their_lines)

    def is_separate(start: int, end: int) -> bool:
        return all((end <= first or start >= last) and (start, end) != (first, last) for first, last, _ in changes)

    kept = [change for change in _changed_lines(lines, our_lines) if is_separate(change[0], change[1])]
    merged: list[str] = []
    position = 0
    for start, end, replacement in sorted([*changes, *kept], key=lambda change: change[:2]):
        merged += [*lines[position:start], *replacement]
        position = end
    return "".join(merged + lines[position:])


def _merge_file(base: str, ours: str, theirs: str) -> tuple[str, int]:
    """The merged text, which ends with a newline unless it is empty, and its number of conflicts."""
    texts = {name: _with_final_newline(text) for name, text in (("ours", ours), ("base", base), ("theirs", theirs))}
    result = _run_git(["git", "merge-file", "-p"], texts, highest_success_status=_MOST_CONFLICTS)
    return result.stdout.decode("utf-8"), result.returncode


def _run_git(command: list[str], texts: dict[str, str], highest_success_status: int) -> subprocess.CompletedProcess[bytes]:
    """Run *command* over files holding *texts*, TextMergeError when it fails."""
    with tempfile.TemporaryDirectory(prefix="gigachad-merge-") as directory:
        for name, text in texts.items():
            (Path(directory) / name).write_text(text, encoding="utf-8", newline="")
        try:
            result = subprocess.run([*command, *texts], cwd=directory, capture_output=True, timeout=_MERGE_SECONDS, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TextMergeError(f"{' '.join(command[:2])} could not run: {exc}") from exc
    if not 0 <= result.returncode <= highest_success_status:
        raise TextMergeError(f"{' '.join(command[:2])} failed: {result.stderr.decode('utf-8', 'replace').strip()}")
    return result


def _with_final_newline(text: str) -> str:
    return text if not text or text.endswith("\n") else text + "\n"
