"""Three-way text merge through `git merge-file`, and the rule every file write with a base follows (`text_over`).

- `merge_theirs` settles conflicting hunks for the other side, so it can drop lines of *ours*
- `merge_separate` refuses them, for callers that must not lose either side
- git counts changes to neighbouring lines as conflicting
- `.canvas` and `.ipynb` files are one JSON document each, a merge by lines can break them: `text_over` never merges them
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

_MERGE_SECONDS = 10
# `git merge-file` exits with the number of conflicts up to this one, a higher status is a failure.
_MOST_CONFLICTS = 127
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


def merge_theirs(base: str, ours: str, theirs: str) -> str:
    """Merge *ours* and *theirs* edits of *base*, a conflict resolves to *theirs* (`git merge-file -p --theirs`).

    Non-empty texts get a final newline first, so a last line that only gained or lost one is not an edit.
    """
    merged, _ = _merge_file(base, ours, theirs, "--theirs")
    return merged


def merge_separate(base: str, ours: str, theirs: str) -> str:
    """Merge *ours* and *theirs* edits of *base*, TextMergeConflict when they touch each other.

    The final newline is no part of the lines compared: it is there or missing as in *ours* if that changed it, else as in *theirs*.
    """
    merged, conflicts = _merge_file(base, ours, theirs)
    if conflicts:
        raise TextMergeConflict("Both sides changed the same lines")
    newline_side = theirs if ours.endswith("\n") == base.endswith("\n") else ours
    return merged if newline_side.endswith("\n") else merged.removesuffix("\n")


def _merge_file(base: str, ours: str, theirs: str, *options: str) -> tuple[str, int]:
    """The merged text and its number of conflicts. Non-empty texts get a final newline first."""
    with tempfile.TemporaryDirectory(prefix="gigachad-merge-") as directory:
        files = []
        for name, text in (("ours", ours), ("base", base), ("theirs", theirs)):
            file = Path(directory) / name
            file.write_text(_with_final_newline(text), encoding="utf-8", newline="")
            files.append(str(file))
        try:
            result = subprocess.run(
                ["git", "merge-file", "-p", *options, *files],
                capture_output=True,
                timeout=_MERGE_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TextMergeError(f"git merge-file could not run: {exc}") from exc
    if not 0 <= result.returncode <= _MOST_CONFLICTS:
        raise TextMergeError(f"git merge-file failed: {result.stderr.decode('utf-8', 'replace').strip()}")
    return result.stdout.decode("utf-8"), result.returncode


def _with_final_newline(text: str) -> str:
    return text if not text or text.endswith("\n") else text + "\n"
