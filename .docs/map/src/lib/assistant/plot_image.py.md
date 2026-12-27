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
| [`FigureNotDrawable`](#interface-FigureNotDrawable) | class | ×1 | ×1 | Plotly itself fails on the figure, so the user would see no plot either; the message is for the script's author. | `src/lib/assistant/plot_image.py:88-89` |
| [`PlotImageFailed`](#interface-PlotImageFailed) | class | ×1 | ×1 | The figure could not be drawn as an image; the message says why. | `src/lib/assistant/plot_image.py:84-85` |
| [`ImageFormat`](#interface-ImageFormat) | constant | ×0 | ×0 |  | `src/lib/assistant/plot_image.py:37` |
| [`MAX_PRINT_PIXELS`](#interface-MAX_PRINT_PIXELS) | constant | ×0 | ×0 |  | `src/lib/assistant/plot_image.py:51` |
| [`draft`](#interface-draft) | function | ×0 | ×0 | *figure* as a PNG for the agent that drew it, with other slider positions below, and what a reader could not read in it. | `src/lib/assistant/plot_image.py:274-276` |
| [`file_stem`](#interface-file_stem) | function | ×0 | ×0 | *name* as a file name that Markdown links and LaTeX take without quoting. | `src/lib/assistant/plot_image.py:263-266` |
| [`print_diagram`](#interface-print_diagram) | function | ×0 | ×0 | The drawing *svg* as a PDF page of its size in CSS pixels, each at most `MAX_PRINT_PIXELS`. | `src/lib/assistant/plot_image.py:279-286` |
| [`render`](#interface-render) | function | ×0 | ×0 | *figure* as an image of *image_format*. | `src/lib/assistant/plot_image.py:269-271` |

<a id="interface-FigureNotDrawable"></a>

**`FigureNotDrawable`** · `src/lib/assistant/plot_image.py:88-89` · class · ×1 files · ×1 uses

```python
class FigureNotDrawable(PlotImageFailed)
```

Plotly itself fails on the figure, so the user would see no plot either; the message is for the script's author.

<a id="interface-PlotImageFailed"></a>

**`PlotImageFailed`** · `src/lib/assistant/plot_image.py:84-85` · class · ×1 files · ×1 uses

```python
class PlotImageFailed(Exception)
```

The figure could not be drawn as an image; the message says why.

<a id="interface-ImageFormat"></a>

**`ImageFormat`** · `src/lib/assistant/plot_image.py:37` · constant · ×0 files · ×0 uses

```python
ImageFormat
```

<a id="interface-MAX_PRINT_PIXELS"></a>

**`MAX_PRINT_PIXELS`** · `src/lib/assistant/plot_image.py:51` · constant · ×0 files · ×0 uses

```python
MAX_PRINT_PIXELS
```

<a id="interface-draft"></a>

**`draft`** · `src/lib/assistant/plot_image.py:274-276` · function · ×0 files · ×0 uses

```python
async def draft(figure: dict[str, Any]) -> tuple[bytes, list[str]]
```

*figure* as a PNG for the agent that drew it, with other slider positions below, and what a reader could not read in it.

<a id="interface-file_stem"></a>

**`file_stem`** · `src/lib/assistant/plot_image.py:263-266` · function · ×0 files · ×0 uses

```python
def file_stem(name: str) -> str
```

*name* as a file name that Markdown links and LaTeX take without quoting.

<a id="interface-print_diagram"></a>

**`print_diagram`** · `src/lib/assistant/plot_image.py:279-286` · function · ×0 files · ×0 uses

```python
async def print_diagram(svg: str, width: float, height: float) -> bytes
```

The drawing *svg* as a PDF page of its size in CSS pixels, each at most `MAX_PRINT_PIXELS`.

<a id="interface-render"></a>

**`render`** · `src/lib/assistant/plot_image.py:269-271` · function · ×0 files · ×0 uses

```python
async def render(figure: dict[str, Any], image_format: ImageFormat) -> bytes
```

*figure* as an image of *image_format*.
