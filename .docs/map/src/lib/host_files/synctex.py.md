# `src/lib/host_files/synctex.py`

SyncTeX lookups between a built PDF and its LaTeX sources.

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/host_files/latex.py`](latex.py.md)
- [`src/lib/host_files/tex_source.py`](tex_source.py.md)

## Imported by

- [`src/backend/routes/latex.py`](../../backend/routes/latex.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SynctexSpot`](#interface-SynctexSpot) | class | ×0 | ×0 | The 1-based *page* and top-left corner of what a source line typeset, in PDF points from the page's top-left, and its… | `src/lib/host_files/synctex.py:48-54` |
| [`SynctexUnavailable`](#interface-SynctexUnavailable) | class | ×0 | ×0 | `synctex` is not installed. | `src/lib/host_files/synctex.py:43-44` |
| [`line_words`](#interface-line_words) | function | ×0 | ×0 | The first distinct words of 4+ letters the source line *text* typesets, without comments, math, `\commands` and options. | `src/lib/host_files/synctex.py:108-114` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_files/synctex.py:40` |
| [`refine_line`](#interface-refine_line) | function | ×0 | ×0 | The first line from the `\begin{frame}` enclosing 1-based *line* of *text* to *line* that holds *word*, else *line*. | `src/lib/host_files/synctex.py:136-150` |
| [`slide_end`](#interface-slide_end) | function | ×0 | ×0 | Where a new frame goes after the slide on 1-based *page* of *root*'s last build, None without such a place. | `src/lib/host_files/synctex.py:201-224` |
| [`synctex_source`](#interface-synctex_source) | function | ×0 | ×0 | The source file, 1-based line and 0-based UTF-8 byte column of the point (*x*, *y*) of *page* in the last build of… | `src/lib/host_files/synctex.py:57-85` |
| [`synctex_view`](#interface-synctex_view) | function | ×0 | ×0 | The 1-based page and top-left corner, in PDF points from the page's top-left, of what 1-based *line* of *file* typeset. | `src/lib/host_files/synctex.py:88-105` |
| [`word_column`](#interface-word_column) | function | ×0 | ×0 | The 0-based UTF-8 byte column of character *offset* of a whole *word* in the source line *text*, else 0. | `src/lib/host_files/synctex.py:153-166` |

<a id="interface-SynctexSpot"></a>

**`SynctexSpot`** · `src/lib/host_files/synctex.py:48-54` · class · ×0 files · ×0 uses

```python
class SynctexSpot
```

The 1-based *page* and top-left corner of what a source line typeset, in PDF points from the page's top-left, and its *words*.

<a id="interface-SynctexUnavailable"></a>

**`SynctexUnavailable`** · `src/lib/host_files/synctex.py:43-44` · class · ×0 files · ×0 uses

```python
class SynctexUnavailable(RuntimeError)
```

`synctex` is not installed.

<a id="interface-line_words"></a>

**`line_words`** · `src/lib/host_files/synctex.py:108-114` · function · ×0 files · ×0 uses

```python
def line_words(text: str) -> list[str]
```

The first distinct words of 4+ letters the source line *text* typesets, without comments, math, `\commands` and options.

<a id="interface-log"></a>

**`log`** · `src/lib/host_files/synctex.py:40` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-refine_line"></a>

**`refine_line`** · `src/lib/host_files/synctex.py:136-150` · function · ×0 files · ×0 uses

```python
def refine_line(text: str, line: int, word: str) -> int
```

The first line from the `\begin{frame}` enclosing 1-based *line* of *text* to *line* that holds *word*, else *line*.

<a id="interface-slide_end"></a>

**`slide_end`** · `src/lib/host_files/synctex.py:201-224` · function · ×0 files · ×0 uses

```python
def slide_end(root: Path, page: int) -> tuple[Path, int] | None
```

Where a new frame goes after the slide on 1-based *page* of *root*'s last build, None without such a place.

A `.tex` file of *root*'s folder and a 1-based line.

<a id="interface-synctex_source"></a>

**`synctex_source`** · `src/lib/host_files/synctex.py:57-85` · function · ×0 files · ×0 uses

```python
def synctex_source(
    root: Path, page: int, x: float, y: float, word: str | None = None, offset: int = 0, occurrence: int = 0,
) -> tuple[Path, int, int] | None
```

The source file, 1-based line and 0-based UTF-8 byte column of the point (*x*, *y*) of *page* in the last build of *root*.

The point is in PDF points from the top-left corner of the 1-based *page*. The clicked *word* refines the line with
`refine_line`, then character *offset* of its *occurrence* on its rendered line gives the column (`word_column`), else
column 0. None without SyncTeX data or a match. Raises `SynctexUnavailable` when `synctex` is missing.

<a id="interface-synctex_view"></a>

**`synctex_view`** · `src/lib/host_files/synctex.py:88-105` · function · ×0 files · ×0 uses

```python
def synctex_view(root: Path, file: Path, line: int) -> SynctexSpot | None
```

The 1-based page and top-left corner, in PDF points from the page's top-left, of what 1-based *line* of *file* typeset.

A line inside a beamer frame asks for the frame's `\\end{frame}` line, which SyncTeX attributes the whole frame to, so the
corner is the frame's and `words` of the line tell where on the page it is. Reads the last build of *root*. None without
SyncTeX data or a match. Raises `SynctexUnavailable` when `synctex` is missing.

<a id="interface-word_column"></a>

**`word_column`** · `src/lib/host_files/synctex.py:153-166` · function · ×0 files · ×0 uses

```python
def word_column(text: str, word: str, offset: int = 0, occurrence: int = 0) -> int
```

The 0-based UTF-8 byte column of character *offset* of a whole *word* in the source line *text*, else 0.

Takes the *occurrence*-th match (from 0, clamped), exact case first.
