"""Plain-text helpers for LaTeX sources: comments, beamer frames, image placeholders and words. Line numbers are 1-based."""

from __future__ import annotations

from dataclasses import dataclass
import re
import string

COMMENT = re.compile(r"(?<!\\)%.*")
# An mwe placeholder image the templates show until the user picks an image: `example-image`, `example-image-16x9`, ...
PLACEHOLDER = re.compile(r"example-image[A-Za-z0-9-]*")


@dataclass(frozen=True)
class FrameInsertion:
    """The *lines* to insert below line *row* (0: above the first line), and where the cursor goes then."""

    row: int
    lines: list[str]
    cursor_row: int


def plain_lines(source: str | list[str]) -> list[str]:
    """The lines of *source* without their comments, a text's lines with their line ends."""
    lines = source.splitlines(keepends=True) if isinstance(source, str) else source
    return [COMMENT.sub("", line) for line in lines]


def frame_begin(lines: list[str]) -> int | None:
    r"""The list index of the `\begin{frame}` line enclosing the last of comment-free *lines*, None outside a frame."""
    last = len(lines) - 1
    for index in range(last, -1, -1):
        opened = lines[index].rfind(r"\begin{frame}")
        # The last line is the frame's own `\end{frame}`, an earlier one closes the previous frame
        closed = lines[index].rfind(r"\end{frame}") if index < last else -1
        if opened > closed:
            return index
        if closed >= 0:
            return None
    return None


def frame_end(lines: list[str], line: int) -> int:
    r"""The `\end{frame}` line of the beamer frame enclosing *line* of *lines*, else *line*."""
    plain = plain_lines(lines)
    if frame_begin(plain[:line]) is None:
        return line
    return next((number for number in range(line, len(plain) + 1) if r"\end{frame}" in plain[number - 1]), line)


def frame_insertion(lines: list[str], cursor_row: int, frame: list[str]) -> FrameInsertion:
    r"""Place a new beamer *frame* after the frame around the cursor, else below the cursor.

    From the preamble or behind the document it goes to the document's end, or right below `\begin{document}` when the end is
    missing. Blank lines part it from its neighbours, the cursor lands on its `\begin{frame}` line.
    """
    plain = plain_lines(lines)
    row = frame_end(lines, cursor_row)
    ending = next((number for number, text in enumerate(plain, 1) if r"\end{document}" in text), None)
    opening = next((number for number, text in enumerate(plain[:ending], 1) if r"\begin{document}" in text), None)
    if opening is not None and row < opening:
        row = opening if ending is None else ending - 1
    if ending is not None and row >= ending:
        row = ending - 1
    begin = next((number for number, text in enumerate(plain_lines(frame), 1) if r"\begin{frame}" in text), 1)
    gap_above = [""] if row > 0 and not _is_blank(lines[row - 1]) else []
    gap_below = [""] if row < len(lines) and not _is_blank(lines[row]) else []
    return FrameInsertion(row, [*gap_above, *frame, *gap_below], row + len(gap_above) + begin)


def fill_placeholder(line: str, path: str) -> str | None:
    """*line* with *path* in place of its first image placeholder, None without one."""
    placeholder = PLACEHOLDER.search(line)
    return None if placeholder is None else line[: placeholder.start()] + path + line[placeholder.end() :]


def whole_word(word: str) -> re.Pattern[str]:
    r"""Matches *word* standing alone, not inside a longer word or a `\command` name."""
    return re.compile(rf"(?<![\w\\]){re.escape(word)}(?!\w)")


def _is_blank(line: str) -> bool:
    return not line.strip(string.whitespace)
