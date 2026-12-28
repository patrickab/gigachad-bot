# `src/lib/assistant/plot_image.py`

Turns a Plotly figure or a drawn diagram into a still PNG or PDF with a headless Chrome.

Consumes:
- Chrome (`BROWSER_PATH`, else agent-browser's), choreographer and the frontend's MathJax

Provides:
- Figure images in the app's light look, and diagram PDFs

Invariants:
- Scripts and network access of model-written figure text stay blocked

Facts:
- One Chrome at a time per backend worker
- The colour list is a hex copy of the frontend's trace colours, which `plotTheme.ts` computes from hues

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imported by

- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FigureNotDrawable`](#interface-FigureNotDrawable) | class | ×1 | ×1 | Plotly itself fails on the figure, so the user would see no plot either. The message is for the script's author. | `src/lib/assistant/plot_image.py:78-79` |
| [`PlotImageFailed`](#interface-PlotImageFailed) | class | ×1 | ×1 | The image could not be drawn. The message says why. | `src/lib/assistant/plot_image.py:74-75` |
| [`ImageFormat`](#interface-ImageFormat) | constant | ×0 | ×0 |  | `src/lib/assistant/plot_image.py:28` |
| [`MAX_PRINT_PIXELS`](#interface-MAX_PRINT_PIXELS) | constant | ×0 | ×0 |  | `src/lib/assistant/plot_image.py:42` |
| [`draft`](#interface-draft) | function | ×0 | ×0 | *figure* as a PNG, with small pictures of other slider positions below, and notes on texts that overlap or are cut off. | `src/lib/assistant/plot_image.py:263-265` |
| [`file_stem`](#interface-file_stem) | function | ×0 | ×0 | *name* as a file name that Markdown links and LaTeX take without quoting. | `src/lib/assistant/plot_image.py:253-256` |
| [`print_diagram`](#interface-print_diagram) | function | ×0 | ×0 | The drawing *svg* as a PDF page of its size in CSS pixels, each at most `MAX_PRINT_PIXELS`. | `src/lib/assistant/plot_image.py:268-275` |
| [`render`](#interface-render) | function | ×0 | ×0 |  | `src/lib/assistant/plot_image.py:259-260` |

<a id="interface-FigureNotDrawable"></a>

**`FigureNotDrawable`** · `src/lib/assistant/plot_image.py:78-79` · class · ×1 files · ×1 uses

```python
class FigureNotDrawable(PlotImageFailed)
```

Plotly itself fails on the figure, so the user would see no plot either. The message is for the script's author.

<a id="interface-PlotImageFailed"></a>

**`PlotImageFailed`** · `src/lib/assistant/plot_image.py:74-75` · class · ×1 files · ×1 uses

```python
class PlotImageFailed(Exception)
```

The image could not be drawn. The message says why.

<a id="interface-ImageFormat"></a>

**`ImageFormat`** · `src/lib/assistant/plot_image.py:28` · constant · ×0 files · ×0 uses

```python
ImageFormat
```

<a id="interface-MAX_PRINT_PIXELS"></a>

**`MAX_PRINT_PIXELS`** · `src/lib/assistant/plot_image.py:42` · constant · ×0 files · ×0 uses

```python
MAX_PRINT_PIXELS
```

<a id="interface-draft"></a>

**`draft`** · `src/lib/assistant/plot_image.py:263-265` · function · ×0 files · ×0 uses

```python
async def draft(figure: dict[str, Any]) -> tuple[bytes, list[str]]
```

*figure* as a PNG, with small pictures of other slider positions below, and notes on texts that overlap or are cut off.

<a id="interface-file_stem"></a>

**`file_stem`** · `src/lib/assistant/plot_image.py:253-256` · function · ×0 files · ×0 uses

```python
def file_stem(name: str) -> str
```

*name* as a file name that Markdown links and LaTeX take without quoting.

<a id="interface-print_diagram"></a>

**`print_diagram`** · `src/lib/assistant/plot_image.py:268-275` · function · ×0 files · ×0 uses

```python
async def print_diagram(svg: str, width: float, height: float) -> bytes
```

The drawing *svg* as a PDF page of its size in CSS pixels, each at most `MAX_PRINT_PIXELS`.

<a id="interface-render"></a>

**`render`** · `src/lib/assistant/plot_image.py:259-260` · function · ×0 files · ×0 uses

```python
async def render(figure: dict[str, Any], image_format: ImageFormat) -> bytes
```
