# `src/lib/host_files/tex_source.py`

Plain-text helpers for LaTeX sources.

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
| [`plain_lines`](#interface-plain_lines) | function | ×3 | ×3 | Strip the comment of each line of *source*, a text (split keeping line ends) or its lines. | `src/lib/host_files/tex_source.py:33-36` |
| [`COMMENT`](#interface-COMMENT) | constant | ×2 | ×4 |  | `src/lib/host_files/tex_source.py:19` |
| [`fill_placeholder`](#interface-fill_placeholder) | function | ×1 | ×1 | *line* with its first `PLACEHOLDER` replaced by *path* taken literally, None without one. | `src/lib/host_files/tex_source.py:82-85` |
| [`frame_begin`](#interface-frame_begin) | function | ×1 | ×1 | The index of the `\begin{frame}` line enclosing the last of comment-free *lines*, None outside a frame. | `src/lib/host_files/tex_source.py:39-50` |
| [`frame_end`](#interface-frame_end) | function | ×1 | ×2 | The `\end{frame}` line of the beamer frame enclosing *line* of *lines*, else *line*. | `src/lib/host_files/tex_source.py:53-58` |
| [`frame_insertion`](#interface-frame_insertion) | function | ×1 | ×1 | Place the beamer *frame* in the source *lines* whose cursor is on *cursor_row*. | `src/lib/host_files/tex_source.py:61-79` |
| [`whole_word`](#interface-whole_word) | function | ×1 | ×2 | *word* standing alone, not inside a longer word or a `\command` name. | `src/lib/host_files/tex_source.py:88-90` |
| [`FrameInsertion`](#interface-FrameInsertion) | class | ×0 | ×0 | Where a new frame goes: its padded *lines* below line *row* (0: above the first line), the cursor then on *cursor_row*. | `src/lib/host_files/tex_source.py:25-30` |
| [`PLACEHOLDER`](#interface-PLACEHOLDER) | constant | ×0 | ×0 |  | `src/lib/host_files/tex_source.py:21` |

<a id="interface-plain_lines"></a>

**`plain_lines`** · `src/lib/host_files/tex_source.py:33-36` · function · ×3 files · ×3 uses

```python
def plain_lines(source: str | list[str]) -> list[str]
```

Strip the comment of each line of *source*, a text (split keeping line ends) or its lines.

<a id="interface-COMMENT"></a>

**`COMMENT`** · `src/lib/host_files/tex_source.py:19` · constant · ×2 files · ×4 uses

```python
COMMENT
```

<a id="interface-fill_placeholder"></a>

**`fill_placeholder`** · `src/lib/host_files/tex_source.py:82-85` · function · ×1 files · ×1 uses

```python
def fill_placeholder(line: str, path: str) -> str | None
```

*line* with its first `PLACEHOLDER` replaced by *path* taken literally, None without one.

<a id="interface-frame_begin"></a>

**`frame_begin`** · `src/lib/host_files/tex_source.py:39-50` · function · ×1 files · ×1 uses

```python
def frame_begin(lines: list[str]) -> int | None
```

The index of the `\begin{frame}` line enclosing the last of comment-free *lines*, None outside a frame.

<a id="interface-frame_end"></a>

**`frame_end`** · `src/lib/host_files/tex_source.py:53-58` · function · ×1 files · ×2 uses

```python
def frame_end(lines: list[str], line: int) -> int
```

The `\end{frame}` line of the beamer frame enclosing *line* of *lines*, else *line*.

<a id="interface-frame_insertion"></a>

**`frame_insertion`** · `src/lib/host_files/tex_source.py:61-79` · function · ×1 files · ×1 uses

```python
def frame_insertion(lines: list[str], cursor_row: int, frame: list[str]) -> FrameInsertion
```

Place the beamer *frame* in the source *lines* whose cursor is on *cursor_row*.

It goes after the frame enclosing the cursor, else below the cursor. From the preamble it goes before `\end{document}`
(below `\begin{document}` without one), from `\end{document}` or after it right before it. A blank line parts it from a
non-blank neighbour, the cursor lands on its `\begin{frame}` line (its first without one).

<a id="interface-whole_word"></a>

**`whole_word`** · `src/lib/host_files/tex_source.py:88-90` · function · ×1 files · ×2 uses

```python
def whole_word(word: str) -> re.Pattern[str]
```

*word* standing alone, not inside a longer word or a `\command` name.

<a id="interface-FrameInsertion"></a>

**`FrameInsertion`** · `src/lib/host_files/tex_source.py:25-30` · class · ×0 files · ×0 uses

```python
class FrameInsertion
```

Where a new frame goes: its padded *lines* below line *row* (0: above the first line), the cursor then on *cursor_row*.

<a id="interface-PLACEHOLDER"></a>

**`PLACEHOLDER`** · `src/lib/host_files/tex_source.py:21` · constant · ×0 files · ×0 uses

```python
PLACEHOLDER
```
