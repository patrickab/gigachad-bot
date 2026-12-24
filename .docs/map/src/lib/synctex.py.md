# `src/lib/synctex.py`

Jumps between a spot in a built PDF and the LaTeX source line that produced it, in both directions.

It reads SyncTeX data, which a LaTeX build writes beside the PDF. SyncTeX alone cannot place lines inside a beamer slide, so the clicked word or the line's words narrow the position down.

Consumes:
- The synctex command line tool and the .synctex.gz file of the last build
- The current LaTeX sources, which may have changed since that build

Provides:
- Source file, line and column for a point in the PDF
- Page, corner and searchable words for a source line
- The last source line of a page's slide, after which a new slide goes

Invariants:
- Lines are 1-based, columns are 0-based UTF-8 byte offsets, points count from the page's top-left

Facts:
- SyncTeX puts a whole beamer slide on its closing line, because beamer reads the slide body as one macro argument
- A clicked word is normalized first, since the PDF may hold ligature glyphs or split accents
- A missing synctex tool raises an error, while missing build data, a failure or the 10 s timeout answer nothing
- Finding a slide's end reads the SyncTeX file itself and needs no synctex tool
- Slide ends are looked for only in .tex files of the main file's folder, build output excluded
- On a page without its own slide the new slide goes after the source line that drew most of it, and when that line is a heading also after the deeper headings right below it

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/latex.py`](latex.py.md)
- [`src/lib/tex_source.py`](tex_source.py.md)

## Imported by

- [`src/backend/routes/latex.py`](../backend/routes/latex.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SynctexSpot`](#interface-SynctexSpot) | class | ×0 | ×0 | The 1-based *page* and top-left corner of what a source line typeset, in PDF points from the page's top-left, and its… | `src/lib/synctex.py:48-54` |
| [`SynctexUnavailable`](#interface-SynctexUnavailable) | class | ×0 | ×0 | `synctex` is not installed. | `src/lib/synctex.py:43-44` |
| [`line_words`](#interface-line_words) | function | ×0 | ×0 | The first distinct words of 4 letters or more the source line *text* typesets, without comments, math, `\commands` and… | `src/lib/synctex.py:108-114` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/synctex.py:40` |
| [`refine_line`](#interface-refine_line) | function | ×0 | ×0 | The first line from the `\begin{frame}` enclosing 1-based *line* of *text* to *line* that holds *word*, else *line*. | `src/lib/synctex.py:136-150` |
| [`slide_end`](#interface-slide_end) | function | ×0 | ×0 | The `.tex` file of *root*'s folder and 1-based line after the slide on 1-based *page* of its last build, where a new… | `src/lib/synctex.py:198-215` |
| [`synctex_source`](#interface-synctex_source) | function | ×0 | ×0 | The source file, 1-based line and 0-based UTF-8 byte column that typeset the point (*x*, *y*) of *page* in the last… | `src/lib/synctex.py:57-85` |
| [`synctex_view`](#interface-synctex_view) | function | ×0 | ×0 | The 1-based page and top-left corner, in PDF points from the page's top-left, of what 1-based *line* of *file* typeset. | `src/lib/synctex.py:88-105` |
| [`word_column`](#interface-word_column) | function | ×0 | ×0 | The 0-based UTF-8 byte column of character *offset* of the *occurrence*-th whole *word* (from 0, clamped) of the source… | `src/lib/synctex.py:153-163` |

<a id="interface-SynctexSpot"></a>

**`SynctexSpot`** · `src/lib/synctex.py:48-54` · class · ×0 files · ×0 uses

```python
class SynctexSpot
```

The 1-based *page* and top-left corner of what a source line typeset, in PDF points from the page's top-left, and its *words*.

<a id="interface-SynctexUnavailable"></a>

**`SynctexUnavailable`** · `src/lib/synctex.py:43-44` · class · ×0 files · ×0 uses

```python
class SynctexUnavailable(RuntimeError)
```

`synctex` is not installed.

<a id="interface-line_words"></a>

**`line_words`** · `src/lib/synctex.py:108-114` · function · ×0 files · ×0 uses

```python
def line_words(text: str) -> list[str]
```

The first distinct words of 4 letters or more the source line *text* typesets, without comments, math, `\commands` and options.

<a id="interface-log"></a>

**`log`** · `src/lib/synctex.py:40` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-refine_line"></a>

**`refine_line`** · `src/lib/synctex.py:136-150` · function · ×0 files · ×0 uses

```python
def refine_line(text: str, line: int, word: str) -> int
```

The first line from the `\begin{frame}` enclosing 1-based *line* of *text* to *line* that holds *word*, else *line*.

<a id="interface-slide_end"></a>

**`slide_end`** · `src/lib/synctex.py:198-215` · function · ×0 files · ×0 uses

```python
def slide_end(root: Path, page: int) -> tuple[Path, int] | None
```

The `.tex` file of *root*'s folder and 1-based line after the slide on 1-based *page* of its last build, where a new frame goes, None without one.

<a id="interface-synctex_source"></a>

**`synctex_source`** · `src/lib/synctex.py:57-85` · function · ×0 files · ×0 uses

```python
def synctex_source(
    root: Path, page: int, x: float, y: float, word: str | None = None, offset: int = 0, occurrence: int = 0,
) -> tuple[Path, int, int] | None
```

The source file, 1-based line and 0-based UTF-8 byte column that typeset the point (*x*, *y*) of *page* in the last build of *root*.

The point is in PDF points from the top-left corner of the 1-based *page*. The clicked *word* refines the line with
`refine_line`, then character *offset* of its *occurrence* on its rendered line gives the column (`word_column`), else
column 0. None without SyncTeX data or a match. Raises `SynctexUnavailable` when `synctex` is missing.

<a id="interface-synctex_view"></a>

**`synctex_view`** · `src/lib/synctex.py:88-105` · function · ×0 files · ×0 uses

```python
def synctex_view(root: Path, file: Path, line: int) -> SynctexSpot | None
```

The 1-based page and top-left corner, in PDF points from the page's top-left, of what 1-based *line* of *file* typeset.

A line inside a beamer frame asks for the frame's `\\end{frame}` line, which SyncTeX attributes the whole frame to, so the
corner is the frame's and `words` of the line tell where on the page it is. Reads the last build of *root*. None without
SyncTeX data or a match. Raises `SynctexUnavailable` when `synctex` is missing.

<a id="interface-word_column"></a>

**`word_column`** · `src/lib/synctex.py:153-163` · function · ×0 files · ×0 uses

```python
def word_column(text: str, word: str, offset: int = 0, occurrence: int = 0) -> int
```

The 0-based UTF-8 byte column of character *offset* of the *occurrence*-th whole *word* (from 0, clamped) of the source line *text*, exact case first, else 0.
