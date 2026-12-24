# `templates/latex/render.py`

Command that builds the example deck and the slide preview images of every presentation template set.
Entry: Command `python templates/latex/render.py [set ...]`: rebuilds example decks and slide previews

The app's slide picker shows a picture of each slide pattern, and agents copy frames from one example deck. Both are generated here from the pattern files, so they match the theme as of the last run. A developer runs it by hand after changing a theme, a pattern or the skeleton.

Consumes:
- The template sets as `src/lib/latex_templates.py` reads them
- `latexmk`, `synctex` and `pdftoppm` on the machine; ImageMagick's `magick` only to shrink the images when present

Provides:
- `example.tex` and `example.pdf` in each presentation set
- One PNG per pattern in `previews/<group>/`, with images of removed patterns deleted

Invariants:
- The skeleton's first line is a comment, its example part starts at the first `\section`, and its last frame is the closing one: the text is cut at exactly these points
- Every id in the table of subsections must match an existing pattern, else the build stops

Facts:
- A pattern's preview is the last PDF page SyncTeX reports for the line of its `\end{frame}`, so a slide with overlays is shown fully revealed
- `example.tex` is written before the build: a failed build leaves the new source beside the old PDF
- Arguments name the sets to build; the draft and letter sets are rejected as unknown because they have no patterns

## Directory

- [`templates/latex/`](../latex.md)

## Imports

- [`src/lib/latex_templates.py`](../../src/lib/latex_templates.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PREVIEW_COLORS`](#interface-PREVIEW_COLORS) | constant | ×0 | ×0 |  | `templates/latex/render.py:15` |
| [`PREVIEW_WIDTH`](#interface-PREVIEW_WIDTH) | constant | ×0 | ×0 |  | `templates/latex/render.py:14` |
| [`SUBSECTIONS`](#interface-SUBSECTIONS) | constant | ×0 | ×0 |  | `templates/latex/render.py:17-29` |
| [`build`](#interface-build) | function | ×0 | ×0 | Write example.tex, build example.pdf in a temp dir and write the previews, exit on failure. | `templates/latex/render.py:104-123` |
| [`frame_page`](#interface-frame_page) | function | ×0 | ×0 | Return the last PDF page SyncTeX puts example.tex's *line* on, the fully revealed overlay of its frame. | `templates/latex/render.py:61-70` |
| [`main`](#interface-main) | function | ×0 | ×0 | Build the named presentation sets or every one. | `templates/latex/render.py:126-137` |
| [`render_tex`](#interface-render_tex) | function | ×0 | ×0 | Return example.tex, the skeleton's example sections replaced by one section per primitive group, and each primitive's… | `templates/latex/render.py:32-58` |
| [`write_preview`](#interface-write_preview) | function | ×0 | ×0 | Rasterize *page* of *pdf* to the PNG *target*, PREVIEW_WIDTH wide, quantized when ImageMagick is installed. | `templates/latex/render.py:73-87` |
| [`write_previews`](#interface-write_previews) | function | ×0 | ×0 | Write previews/&lt;group>/&lt;NN>-&lt;name>.png for every primitive from its page of the built PDF, remove stale ones. | `templates/latex/render.py:90-101` |

<a id="interface-PREVIEW_COLORS"></a>

**`PREVIEW_COLORS`** · `templates/latex/render.py:15` · constant · ×0 files · ×0 uses

```python
PREVIEW_COLORS
```

<a id="interface-PREVIEW_WIDTH"></a>

**`PREVIEW_WIDTH`** · `templates/latex/render.py:14` · constant · ×0 files · ×0 uses

```python
PREVIEW_WIDTH
```

<a id="interface-SUBSECTIONS"></a>

**`SUBSECTIONS`** · `templates/latex/render.py:17-29` · constant · ×0 files · ×0 uses

```python
SUBSECTIONS
```

<a id="interface-build"></a>

**`build`** · `templates/latex/render.py:104-123` · function · ×0 files · ×0 uses

```python
def build(template: latex_templates.TemplateSet) -> None
```

Write example.tex, build example.pdf in a temp dir and write the previews, exit on failure.

<a id="interface-frame_page"></a>

**`frame_page`** · `templates/latex/render.py:61-70` · function · ×0 files · ×0 uses

```python
def frame_page(work: Path, line: int) -> int
```

Return the last PDF page SyncTeX puts example.tex's *line* on, the fully revealed overlay of its frame.

<a id="interface-main"></a>

**`main`** · `templates/latex/render.py:126-137` · function · ×0 files · ×0 uses

```python
def main() -> None
```

Build the named presentation sets or every one.

<a id="interface-render_tex"></a>

**`render_tex`** · `templates/latex/render.py:32-58` · function · ×0 files · ×0 uses

```python
def render_tex(template: latex_templates.TemplateSet) -> tuple[str, dict[Path, int]]
```

Return example.tex, the skeleton's example sections replaced by one section per primitive group, and each primitive's 1-based `\end{frame}` line in it.

<a id="interface-write_preview"></a>

**`write_preview`** · `templates/latex/render.py:73-87` · function · ×0 files · ×0 uses

```python
def write_preview(pdf: Path, page: int, target: Path) -> None
```

Rasterize *page* of *pdf* to the PNG *target*, PREVIEW_WIDTH wide, quantized when ImageMagick is installed.

<a id="interface-write_previews"></a>

**`write_previews`** · `templates/latex/render.py:90-101` · function · ×0 files · ×0 uses

```python
def write_previews(template: latex_templates.TemplateSet, work: Path, lines: dict[Path, int]) -> None
```

Write previews/<group>/<NN>-<name>.png for every primitive from its page of the built PDF, remove stale ones.
