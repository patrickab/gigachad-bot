# `src/lib/host_files/tex_source.py`

Text helpers for LaTeX sources: comments, slide (beamer frame) boundaries, image placeholders and words.

Provides:
- Stripping comments, finding the frame around a line and placing a new frame after it or at the document's end
- Filling the first `example-image...` placeholder and matching a whole word outside command names

Facts:
- Line numbers are 1-based, but `frame_begin` returns a 0-based list index and expects lines without comments
- Frames are recognised by the literal `\begin{frame}` and `\end{frame}`

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imported by

- [`src/lib/host_files/latex.py`](latex.py.md)
- [`src/lib/host_files/latex_templates.py`](latex_templates.py.md)
- [`src/lib/host_files/synctex.py`](synctex.py.md)
- [`src/lib/host_programs/neovim_session.py`](../host_programs/neovim_session.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`plain_lines`](#interface-plain_lines) | function | ×3 | ×3 | The lines of *source* without their comments, a text's lines with their line ends. | `src/lib/host_files/tex_source.py:23-26` |
| [`COMMENT`](#interface-COMMENT) | constant | ×2 | ×4 |  | `src/lib/host_files/tex_source.py:9` |
| [`fill_placeholder`](#interface-fill_placeholder) | function | ×1 | ×1 | *line* with *path* in place of its first image placeholder, None without one. | `src/lib/host_files/tex_source.py:71-74` |
| [`frame_begin`](#interface-frame_begin) | function | ×1 | ×1 | The list index of the `\begin{frame}` line enclosing the last of comment-free *lines*, None outside a frame. | `src/lib/host_files/tex_source.py:29-40` |
| [`frame_end`](#interface-frame_end) | function | ×1 | ×2 | The `\end{frame}` line of the beamer frame enclosing *line* of *lines*, else *line*. | `src/lib/host_files/tex_source.py:43-48` |
| [`frame_insertion`](#interface-frame_insertion) | function | ×1 | ×1 | Place a new beamer *frame* after the frame around the cursor, else below the cursor. | `src/lib/host_files/tex_source.py:51-68` |
| [`whole_word`](#interface-whole_word) | function | ×1 | ×2 | Matches *word* standing alone, not inside a longer word or a `\command` name. | `src/lib/host_files/tex_source.py:77-79` |
| [`FrameInsertion`](#interface-FrameInsertion) | class | ×0 | ×0 | The *lines* to insert below line *row* (0: above the first line), and where the cursor goes then. | `src/lib/host_files/tex_source.py:15-20` |
| [`PLACEHOLDER`](#interface-PLACEHOLDER) | constant | ×0 | ×0 |  | `src/lib/host_files/tex_source.py:11` |

<a id="interface-plain_lines"></a>

**`plain_lines`** · `src/lib/host_files/tex_source.py:23-26` · function · ×3 files · ×3 uses

```python
def plain_lines(source: str | list[str]) -> list[str]
```

The lines of *source* without their comments, a text's lines with their line ends.

<a id="interface-COMMENT"></a>

**`COMMENT`** · `src/lib/host_files/tex_source.py:9` · constant · ×2 files · ×4 uses

```python
COMMENT
```

<a id="interface-fill_placeholder"></a>

**`fill_placeholder`** · `src/lib/host_files/tex_source.py:71-74` · function · ×1 files · ×1 uses

```python
def fill_placeholder(line: str, path: str) -> str | None
```

*line* with *path* in place of its first image placeholder, None without one.

<a id="interface-frame_begin"></a>

**`frame_begin`** · `src/lib/host_files/tex_source.py:29-40` · function · ×1 files · ×1 uses

```python
def frame_begin(lines: list[str]) -> int | None
```

The list index of the `\begin{frame}` line enclosing the last of comment-free *lines*, None outside a frame.

<a id="interface-frame_end"></a>

**`frame_end`** · `src/lib/host_files/tex_source.py:43-48` · function · ×1 files · ×2 uses

```python
def frame_end(lines: list[str], line: int) -> int
```

The `\end{frame}` line of the beamer frame enclosing *line* of *lines*, else *line*.

<a id="interface-frame_insertion"></a>

**`frame_insertion`** · `src/lib/host_files/tex_source.py:51-68` · function · ×1 files · ×1 uses

```python
def frame_insertion(lines: list[str], cursor_row: int, frame: list[str]) -> FrameInsertion
```

Place a new beamer *frame* after the frame around the cursor, else below the cursor.

From the preamble or behind the document it goes to the document's end, or right below `\begin{document}` when the end is
missing. Blank lines part it from its neighbours, the cursor lands on its `\begin{frame}` line.

<a id="interface-whole_word"></a>

**`whole_word`** · `src/lib/host_files/tex_source.py:77-79` · function · ×1 files · ×2 uses

```python
def whole_word(word: str) -> re.Pattern[str]
```

Matches *word* standing alone, not inside a longer word or a `\command` name.

<a id="interface-FrameInsertion"></a>

**`FrameInsertion`** · `src/lib/host_files/tex_source.py:15-20` · class · ×0 files · ×0 uses

```python
class FrameInsertion
```

The *lines* to insert below line *row* (0: above the first line), and where the cursor goes then.

<a id="interface-PLACEHOLDER"></a>

**`PLACEHOLDER`** · `src/lib/host_files/tex_source.py:11` · constant · ×0 files · ×0 uses

```python
PLACEHOLDER
```
