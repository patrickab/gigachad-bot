# `src/lib/host_files/synctex.py`

Maps between places in a built LaTeX PDF and lines in its sources, in both directions.

It lets the LaTeX routes jump from a click in the PDF to the source and back, and find where to insert a new slide after the one shown. SyncTeX is the position data a TeX build writes beside the PDF.

Consumes:
- The `synctex` command and the last build's `.synctex.gz` of the root document

Provides:
- PDF point to source line and column, source line to page and point with words to highlight, and the source line below which a new frame follows a page's slide
- None without SyncTeX data or a match; `SynctexUnavailable` from the two point lookups when `synctex` is not installed

Facts:
- SyncTeX puts a whole beamer frame on its `\end{frame}` line, so the exact line is found again by searching the frame for the clicked word
- Pages and lines are 1-based, columns are 0-based UTF-8 bytes, points are PDF points from the top left
- The clicked word is NFKC-normalised because a PDF may hold ligatures or decomposed accents
- `slide_end` parses `.synctex.gz` itself and accepts only `.tex` files inside the root's folder, outside the build folder
- A `synctex` run is limited to 10 s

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
| [`SourcePosition`](#interface-SourcePosition) | class | ×0 | ×0 | A line of a source file, with the 0-based *column* in UTF-8 bytes where it is known. | `src/lib/host_files/synctex.py:57-62` |
| [`SynctexSpot`](#interface-SynctexSpot) | class | ×0 | ×0 | The page and top-left corner of what a source line typeset, and the first *words* to find there. | `src/lib/host_files/synctex.py:47-53` |
| [`SynctexUnavailable`](#interface-SynctexUnavailable) | class | ×0 | ×0 | `synctex` is not installed. | `src/lib/host_files/synctex.py:42-43` |
| [`line_words`](#interface-line_words) | function | ×0 | ×0 | The first distinct words of 4 letters or more that the source line *text* typesets. | `src/lib/host_files/synctex.py:110-116` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_files/synctex.py:39` |
| [`refine_line`](#interface-refine_line) | function | ×0 | ×0 | The first line that holds *word* in the beamer frame around *line* of *text*, up to *line*, else *line*. | `src/lib/host_files/synctex.py:138-151` |
| [`slide_end`](#interface-slide_end) | function | ×0 | ×0 | The line in a `.tex` file of *root*'s folder below which a new frame follows the slide on *page*. | `src/lib/host_files/synctex.py:199-219` |
| [`synctex_source`](#interface-synctex_source) | function | ×0 | ×0 | The source of the point (*x*, *y*) of *page*. | `src/lib/host_files/synctex.py:65-91` |
| [`synctex_view`](#interface-synctex_view) | function | ×0 | ×0 | Where *line* of *file* landed. For a line inside a beamer frame the corner is the frame's, only the words are the… | `src/lib/host_files/synctex.py:94-107` |
| [`word_column`](#interface-word_column) | function | ×0 | ×0 | The UTF-8 byte column of character *offset* of the *occurrence*-th *word* in the source line *text*, 0 without the word. | `src/lib/host_files/synctex.py:154-166` |

<a id="interface-SourcePosition"></a>

**`SourcePosition`** · `src/lib/host_files/synctex.py:57-62` · class · ×0 files · ×0 uses

```python
class SourcePosition
```

A line of a source file, with the 0-based *column* in UTF-8 bytes where it is known.

<a id="interface-SynctexSpot"></a>

**`SynctexSpot`** · `src/lib/host_files/synctex.py:47-53` · class · ×0 files · ×0 uses

```python
class SynctexSpot
```

The page and top-left corner of what a source line typeset, and the first *words* to find there.

<a id="interface-SynctexUnavailable"></a>

**`SynctexUnavailable`** · `src/lib/host_files/synctex.py:42-43` · class · ×0 files · ×0 uses

```python
class SynctexUnavailable(RuntimeError)
```

`synctex` is not installed.

<a id="interface-line_words"></a>

**`line_words`** · `src/lib/host_files/synctex.py:110-116` · function · ×0 files · ×0 uses

```python
def line_words(text: str) -> list[str]
```

The first distinct words of 4 letters or more that the source line *text* typesets.

<a id="interface-log"></a>

**`log`** · `src/lib/host_files/synctex.py:39` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-refine_line"></a>

**`refine_line`** · `src/lib/host_files/synctex.py:138-151` · function · ×0 files · ×0 uses

```python
def refine_line(text: str, line: int, word: str) -> int
```

The first line that holds *word* in the beamer frame around *line* of *text*, up to *line*, else *line*.

<a id="interface-slide_end"></a>

**`slide_end`** · `src/lib/host_files/synctex.py:199-219` · function · ×0 files · ×0 uses

```python
def slide_end(root: Path, page: int) -> SourcePosition | None
```

The line in a `.tex` file of *root*'s folder below which a new frame follows the slide on *page*.

<a id="interface-synctex_source"></a>

**`synctex_source`** · `src/lib/host_files/synctex.py:65-91` · function · ×0 files · ×0 uses

```python
def synctex_source(
    root: Path, page: int, x: float, y: float, word: str | None = None, offset: int = 0, occurrence: int = 0,
) -> SourcePosition | None
```

The source of the point (*x*, *y*) of *page*.

The clicked *word* makes it exact: character *offset* of its *occurrence* (from 0) among equal words of its rendered line.

<a id="interface-synctex_view"></a>

**`synctex_view`** · `src/lib/host_files/synctex.py:94-107` · function · ×0 files · ×0 uses

```python
def synctex_view(root: Path, file: Path, line: int) -> SynctexSpot | None
```

Where *line* of *file* landed. For a line inside a beamer frame the corner is the frame's, only the words are the line's.

<a id="interface-word_column"></a>

**`word_column`** · `src/lib/host_files/synctex.py:154-166` · function · ×0 files · ×0 uses

```python
def word_column(text: str, word: str, offset: int = 0, occurrence: int = 0) -> int
```

The UTF-8 byte column of character *offset* of the *occurrence*-th *word* in the source line *text*, 0 without the word.

Both count from 0, one that is too high means the last. Words in another case count only when none has the exact case.
