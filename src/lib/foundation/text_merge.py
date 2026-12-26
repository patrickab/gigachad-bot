"""Three-way text merge through `git merge-file`, and the rule every file write with a base follows (`text_over`).

- `merge_theirs` settles lines both sides changed for the other side, so it can drop lines of *ours*
- `merge_separate` refuses them, for callers that must not lose either side
- git counts changes to neighbouring lines as conflicting: `merge_theirs` keeps both, `merge_separate` refuses them
- `.canvas` and `.ipynb` files are one JSON document each, a merge by lines can break them: `text_over` never merges them
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile

_MERGE_SECONDS = 10
# `git merge-file` exits with the number of conflicts up to this one, a higher status is a failure.
_MOST_CONFLICTS = 127
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
_UNMERGEABLE_SUFFIXES = (".canvas", ".ipynb")


class TextMergeError(RuntimeError):
    """`git` is missing or `git merge-file` failed."""


class TextMergeConflict(Exception):
    """Both sides changed the same lines, or a file that is never merged."""


def text_over(name: str, content: str, base: str | None, stored: str | None) -> str:
    """The text to store when *content*, made from *base*, is written to the file *name* that holds *stored*.

    - No *base* or nothing *stored*: *content*
    - Changes *stored* got since *base* are merged in, TextMergeConflict when they touch those of *content*
    - A file that is never merged raises TextMergeConflict on any such change
    """
    if base is None or stored is None or stored in (base, content):
        return content
    if name.lower().endswith(_UNMERGEABLE_SUFFIXES):
        raise TextMergeConflict(f"{name} changed and cannot be merged")
    return merge_separate(base, content, stored)


def is_same_text(one: str, other: str) -> bool:
    """Whether both texts have the same lines, a missing final newline does not count."""
    return _with_final_newline(one) == _with_final_newline(other)


def merge_theirs(base: str, ours: str, theirs: str) -> str:
    """Merge *ours* and *theirs* edits of *base*, a line both changed or a place both inserted at takes *theirs*.

    Non-empty texts get a final newline first, so a last line that only gained or lost one is not an edit.
    """
    merged, conflicts = _merge_file(base, ours, theirs)
    return _merge_lines(base, ours, theirs) if conflicts else merged


def merge_separate(base: str, ours: str, theirs: str) -> str:
    """Merge *ours* and *theirs* edits of *base*, TextMergeConflict when they touch each other.

    The final newline is no part of the lines compared: it is there or missing as in *ours* if that changed it, else as in *theirs*.
    """
    merged, conflicts = _merge_file(base, ours, theirs)
    if conflicts:
        raise TextMergeConflict("Both sides changed the same lines")
    newline_side = theirs if ours.endswith("\n") == base.endswith("\n") else ours
    return merged if newline_side.endswith("\n") else merged.removesuffix("\n")


def _lines(text: str) -> list[str]:
    """The lines of *text* as git counts them, each with its newline."""
    return [f"{line}\n" for line in _with_final_newline(text).split("\n")[:-1]]


def _changed_lines(base: list[str], text: list[str]) -> list[tuple[int, int, list[str]]]:
    """The changes from *base* to *text*: the base lines from the first up to the second index became the given ones."""
    options = ["--unified=0", "--inter-hunk-context=0", "--no-color", "--no-ext-diff", "--no-textconv", "--text"]
    command = ["git", "diff", "--no-index", *options]
    hunks = _run_git(command, {"base": "".join(base), "text": "".join(text)}, most=1).stdout.decode("utf-8", "replace")
    changes = []
    for start, count, first, length in _HUNK.findall(hunks):
        counts = [int(number or 1) for number in (count, length)]
        # A side without lines names the line before the change
        begin, from_line = (int(at) - (size > 0) for at, size in zip((start, first), counts, strict=True))
        changes.append((begin, begin + counts[0], text[from_line : from_line + counts[1]]))
    return changes


def _merge_lines(base: str, ours: str, theirs: str) -> str:
    """All changes of *theirs*, with those of *ours* that share no base line and no place of insertion with them."""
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
    """The merged text and its number of conflicts. Non-empty texts get a final newline first."""
    texts = {name: _with_final_newline(text) for name, text in (("ours", ours), ("base", base), ("theirs", theirs))}
    result = _run_git(["git", "merge-file", "-p"], texts, most=_MOST_CONFLICTS)
    return result.stdout.decode("utf-8"), result.returncode


def _run_git(command: list[str], texts: dict[str, str], most: int) -> subprocess.CompletedProcess[bytes]:
    """Run *command* over files holding *texts*, TextMergeError when it exits with more than *most*."""
    with tempfile.TemporaryDirectory(prefix="gigachad-merge-") as directory:
        for name, text in texts.items():
            (Path(directory) / name).write_text(text, encoding="utf-8", newline="")
        try:
            result = subprocess.run([*command, *texts], cwd=directory, capture_output=True, timeout=_MERGE_SECONDS, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TextMergeError(f"{' '.join(command[:2])} could not run: {exc}") from exc
    if not 0 <= result.returncode <= most:
        raise TextMergeError(f"{' '.join(command[:2])} failed: {result.stderr.decode('utf-8', 'replace').strip()}")
    return result


def _with_final_newline(text: str) -> str:
    return text if not text or text.endswith("\n") else text + "\n"
