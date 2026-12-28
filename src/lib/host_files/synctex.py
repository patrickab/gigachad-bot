"""SyncTeX lookups between a built PDF and its LaTeX sources, in both directions.

Pages and lines are 1-based, points lie in PDF points from a page's top-left corner. Every lookup reads the last build of the
root document and answers None without SyncTeX data or a match.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import gzip
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
import zlib

from lib.host_files.latex import BUILD_DIRECTORY, build_output
from lib.host_files.tex_source import COMMENT, frame_begin, frame_end, plain_lines, whole_word

_SYNCTEX_TIMEOUT_SECONDS = 10
_VIEW_WORDS = 8
# Arguments that typeset no text of their own: environment names, files, labels, colors, links
_UNTYPESET_ARGUMENT = re.compile(
    r"\\(?:begin|end|includegraphics|input|include|label|ref|eqref|cref|Cref|autoref|cite[pt]?|usepackage|usetheme"
    r"|documentclass|textcolor|color|colorbox|href|url|hspace|vspace)\*?\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}"
)
_INLINE_MATH = re.compile(r"(?<!\\)\$[^$]*(?<!\\)\$")
_OPTIONS = re.compile(r"\[[^\]]*\]|<[^<>]*>")
_COMMAND = re.compile(r"\\(?:[A-Za-z@]+\*?|.)")
_WORD = re.compile(r"[^\W\d_]{4,}")
# A SyncTeX record of a box, kern, glue, math node or rule: `<kind><input tag>,<line>[,<column>]:...`
_SYNCTEX_RECORD = re.compile(r"[\[(vhxkg$r](\d+),(\d+)")
_HEADING = re.compile(r"\\(?P<sub>(?:sub)*)section\b")

log = logging.getLogger(__name__)


class SynctexUnavailable(RuntimeError):
    """`synctex` is not installed."""


@dataclass(frozen=True)
class SynctexSpot:
    """The page and top-left corner of what a source line typeset, and the first *words* to find there."""

    page: int
    x: float
    y: float
    words: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SourcePosition:
    """A line of a source file, with the 0-based *column* in UTF-8 bytes where it is known."""

    path: Path
    line: int
    column: int = 0


def synctex_source(
    root: Path, page: int, x: float, y: float, word: str | None = None, offset: int = 0, occurrence: int = 0,
) -> SourcePosition | None:
    """The source of the point (*x*, *y*) of *page*.

    The clicked *word* makes it exact: character *offset* of its *occurrence* (from 0) among equal words of its rendered line.
    """
    # synctex finds `<stem>.synctex.gz` beside the PDF it is given, which need not exist
    result = _run_synctex(root, ["edit", "-o", f"{page}:{x}:{y}:{build_output(root, '.pdf')}"])
    if result is None:
        return None
    match = _first_synctex_match(result, root.parent)
    if match is None:
        return None
    if not word:
        return match
    try:
        text = match.path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return match
    # The PDF may hold a ligature glyph (`ﬁ`) or a decomposed accent where the source spells plain letters
    typeset = unicodedata.normalize("NFKC", word)
    offset = len(unicodedata.normalize("NFKC", word[:max(offset, 0)]))
    line = refine_line(text, match.line, typeset)
    lines = text.splitlines()
    column = word_column(lines[line - 1], typeset, offset, occurrence) if line <= len(lines) else 0
    return SourcePosition(match.path, line, column)


def synctex_view(root: Path, file: Path, line: int) -> SynctexSpot | None:
    """Where *line* of *file* landed. For a line inside a beamer frame the corner is the frame's, only the words are the line's."""
    try:
        lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    pdf = build_output(root, ".pdf")
    # SyncTeX puts a whole frame on its `\end{frame}` line
    result = _run_synctex(root, ["view", "-i", f"{frame_end(lines, line)}:0:{file}", "-o", str(pdf)])
    box = None if result is None else _first_synctex_box(result)
    if box is None:
        return None
    page, x, y = box
    return SynctexSpot(page=page, x=x, y=y, words=line_words(lines[line - 1]) if line <= len(lines) else [])


def line_words(text: str) -> list[str]:
    """The first distinct words of 4 letters or more that the source line *text* typesets."""
    plain = COMMENT.sub("", text)
    for pattern in (_UNTYPESET_ARGUMENT, _INLINE_MATH, _OPTIONS):
        plain = pattern.sub(" ", plain)
    words = dict.fromkeys(_WORD.findall(_COMMAND.sub(" ", plain)))
    return list(words)[:_VIEW_WORDS]


def _run_synctex(root: Path, arguments: list[str]) -> str | None:
    """The output of `synctex <arguments>`, None without SyncTeX data of *root*, on failure or timeout."""
    if shutil.which("synctex") is None:
        raise SynctexUnavailable("synctex is not installed on the server, install a TeX distribution such as TeX Live")
    if not build_output(root, ".synctex.gz").is_file():
        return None
    try:
        result = subprocess.run(
            ["synctex", *arguments], cwd=root.parent, stdin=subprocess.DEVNULL, capture_output=True,
            timeout=_SYNCTEX_TIMEOUT_SECONDS, check=False,
        )
    except subprocess.TimeoutExpired:
        log.warning("synctex timed out for %s", root)
        return None
    if result.returncode != 0:
        return None
    return result.stdout.decode("utf-8", errors="replace")


def refine_line(text: str, line: int, word: str) -> int:
    """The first line that holds *word* in the beamer frame around *line* of *text*, up to *line*, else *line*."""
    # beamer reads a frame body as a macro argument, so SyncTeX puts all of it on the frame's `\end{frame}` line
    lines = plain_lines(text.splitlines()[:line])
    begin = frame_begin(lines)
    if begin is None:
        return line
    frame = list(enumerate(lines[begin:], start=begin + 1))
    whole, folded = whole_word(word), word.casefold()
    holds = (
        whole.search, re.compile(whole.pattern, re.IGNORECASE).search,
        lambda entry: word in entry, lambda entry: folded in entry.casefold(),
    )
    return next((number for test in holds for number, entry in frame if test(entry)), line)


def word_column(text: str, word: str, offset: int = 0, occurrence: int = 0) -> int:
    """The UTF-8 byte column of character *offset* of the *occurrence*-th *word* in the source line *text*, 0 without the word.

    Both count from 0, one that is too high means the last. Words in another case count only when none has the exact case.
    """
    plain = COMMENT.sub("", text)
    whole = whole_word(word)
    matches = list(whole.finditer(plain)) or list(re.compile(whole.pattern, re.IGNORECASE).finditer(plain))
    if not matches:
        return 0
    match = matches[min(max(occurrence, 0), len(matches) - 1)]
    character = match.start() + min(max(offset, 0), len(match.group()) - 1)
    return len(text[:character].encode("utf-8"))


def _first_synctex_match(output: str, folder: Path) -> SourcePosition | None:
    """The first match in the *output* of `synctex edit` run in *folder*."""
    source: Path | None = None
    for line in output.splitlines():
        key, _, value = line.partition(":")
        if key == "Input":
            source = Path(os.path.normpath(folder / value))
        elif key == "Line" and source is not None:
            number = int(value) if value.strip().isdigit() else 0
            return SourcePosition(source, number) if number >= 1 else None
    return None


def _first_synctex_box(output: str) -> tuple[int, float, float] | None:
    """The page and top-left corner of the first box in the *output* of `synctex view`."""
    fields: dict[str, str] = {}
    for line in output.splitlines():
        key, _, value = line.partition(":")
        if key == "Page" and fields:
            break  # the next record
        # The box has its left edge at `h` and its baseline at `v`, and rises `H` above that
        if key in ("Page", "h", "v", "H"):
            fields[key] = value.strip()
    try:
        page, left, baseline, height = int(fields["Page"]), float(fields["h"]), float(fields["v"]), float(fields["H"])
    except (KeyError, ValueError):
        return None
    return (page, left, max(0.0, baseline - height)) if page >= 1 else None


def slide_end(root: Path, page: int) -> SourcePosition | None:
    """The line in a `.tex` file of *root*'s folder below which a new frame follows the slide on *page*."""
    folder = root.parent.resolve()
    sources: dict[Path, list[str]] = {}
    ends: Counter[tuple[Path, int]] = Counter()
    for (name, line), count in _page_lines(build_output(root, ".synctex.gz"), page).items():
        path = Path(os.path.normpath(root.parent / name))
        if path not in sources:
            sources[path] = _source_lines(path, folder)
        if sources[path]:
            ends[path, frame_end(sources[path], line)] += count
    # SyncTeX puts a whole frame on its `\end{frame}` line.
    # A page without one is drawn by a command, e.g. a theme's chapter slide by `\section`
    framed = Counter(
        {(path, line): count for (path, line), count in ends.items() if r"\end{frame}" in _plain_line(sources[path], line)}
    )
    best = (framed or ends).most_common(1)
    if not best:
        return None
    (path, line), _ = best[0]
    return SourcePosition(path, line if framed else _after_headings(sources[path], line))


def _page_lines(synctex: Path, page: int) -> Counter[tuple[str, int]]:
    """How many records of *page* the SyncTeX file *synctex* puts on each input file, as named there, and line."""
    inputs: dict[str, str] = {}
    tags: Counter[tuple[str, int]] = Counter()
    try:
        with gzip.open(synctex, "rt", encoding="utf-8", errors="replace") as file:
            on_page = False
            for entry in file:
                if entry.startswith("Input:"):
                    tag, _, name = entry[len("Input:"):].rstrip("\n").partition(":")
                    inputs[tag] = name
                elif entry.startswith("{"):
                    on_page = entry[1:].strip() == str(page)
                elif entry.startswith("}") and on_page:
                    break
                elif on_page and (record := _SYNCTEX_RECORD.match(entry)):
                    tags[record[1], int(record[2])] += 1
    except (OSError, EOFError, zlib.error):
        return Counter()
    lines: Counter[tuple[str, int]] = Counter()
    for (tag, line), count in tags.items():
        if tag in inputs:
            lines[inputs[tag], line] += count
    return lines


def _source_lines(path: Path, folder: Path) -> list[str]:
    """The lines of *path* when it is a readable `.tex` source in the resolved *folder*, else none."""
    resolved = path.resolve()
    if path.suffix != ".tex" or not resolved.is_relative_to(folder) or BUILD_DIRECTORY in resolved.relative_to(folder).parts:
        return []
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _plain_line(lines: list[str], line: int) -> str:
    """*line* of *lines* without its comment, empty past the end."""
    return COMMENT.sub("", lines[line - 1]) if 1 <= line <= len(lines) else ""


def _after_headings(lines: list[str], line: int) -> int:
    r"""The last deeper heading right below the heading on *line*, such as `\subsection` below `\section`, else *line*."""
    heading = _HEADING.search(_plain_line(lines, line))
    if heading is None:
        return line
    depth = len(heading["sub"])
    end = line
    for number in range(line + 1, len(lines) + 1):
        text = _plain_line(lines, number)
        below = _HEADING.search(text)
        if below is not None and len(below["sub"]) > depth:
            end = number
        elif text.strip():
            break
    return end
