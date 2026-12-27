"""Still images of visuals: a Plotly figure as the PNG an agent checks it by or the PDF for a LaTeX document, a diagram as such a PDF.

- Consumes the figure as JSON, Chrome (`BROWSER_PATH`, else the one agent-browser installed) and the frontend's MathJax
- Provides `render`, `print_diagram` for an SVG the app has drawn, and `file_stem`, what to call the file
- A plot's look is the app's light theme on white, whatever theme the user has
  (`src/frontend/components/content/plotTheme.ts` themes the live plot)
- Chrome draws the figure in a page with the app's own font and MathJax and photographs or prints it. Not Kaleido: it exports
  through an SVG image, which sees no font of its page, and without a network formulas stay `$…$` text silently
- Each image starts a Chrome of its own, about 1 s; one at a time, so that several agents do not take the cores
"""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Any, Literal
import unicodedata

import plotly

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import choreographer

ImageFormat = Literal["png", "pdf"]

_logger = logging.getLogger(__name__)

_FRONTEND = Path(__file__).resolve().parents[3] / "src/frontend"
_MATHJAX = _FRONTEND / "node_modules/mathjax/es5/tex-svg.js"
_KATEX_STYLES = _FRONTEND / "node_modules/katex/dist/katex.min.css"
_FONT_FILE = _FRONTEND / "app/fonts/Outfit-Variable.woff2"
_BROWSERS = Path.home() / ".agent-browser/browsers"
_PLOTLY = Path(plotly.__file__).parent / "package_data/plotly.min.js"
_TIMEOUT_SECONDS = 30
_CLOSE_SECONDS = 5
_CSS_PIXELS_PER_INCH = 96
# Chrome prints no page beyond 200 inches.
MAX_PRINT_PIXELS = 19_200
# The width a plot has in a chat, so that a crowded label shows in the image too.
_WIDTH = 760
_ROW_HEIGHT = 456
_MAX_ROWS = 6
_PNG_SCALE = 1.5
_MAX_STEM_LENGTH = 60

_INK = "#2b2926"
_GRID = "#e1dfda"
_FONT = "Outfit, system-ui, sans-serif"
# `LIGHT_COLORWAY` of plotTheme.ts as hex.
_COLORWAY = ["#1f6cb0", "#a74541", "#1d7d3e", "#894d97", "#007d86", "#9d5300"]
_AXIS = re.compile(r"[xy]axis\d*")
_SCENE = re.compile(r"scene\d*")
_SIZING = {"autosize", "height", "width"}

# One worker draws one image at a time; the threads other requests share stay free while drawings wait.
_drawing = ThreadPoolExecutor(max_workers=1, thread_name_prefix="plot-image")


class PlotImageFailed(Exception):
    """The figure could not be drawn as an image; the message says why."""


class FigureNotDrawable(PlotImageFailed):
    """Plotly itself fails on the figure, so the user would see no plot either; the message is for the script's author."""


# Starts the message of an error that Plotly throws on a figure, as opposed to one of the page around it.
_PLOTLY_ERROR = "Plotly fails on this figure: "
# How Plotly words that a map's style, tiles or outlines did not load: the network's fault, the figure may be right.
_LOAD_ERRORS = ("Map error", "unexpected error while fetching")

_STYLES = f"""<style>
  @font-face {{ font-family: Outfit; font-weight: 100 900; src: url("{_FONT_FILE.as_uri()}") }}
  @page {{ margin: 0 }}
  body {{ margin: 0 }}
  svg {{ display: block }}
</style>"""

_PLOT_PAGE = f"""<!doctype html><meta charset="utf-8">{_STYLES}
<div id="plot"></div>
<script>window.MathJax = {{ startup: {{ typeset: false }} }}</script>
<script src="{_MATHJAX.as_uri()}"></script>
<script src="{_PLOTLY.as_uri()}"></script>
<script>
  async function draw(figure) {{
    // Plotly measures its texts as it draws
    await Promise.all([400, 700].map((weight) => document.fonts.load(`${{weight}} 12px Outfit`)))
    await MathJax.startup.promise
    // Not `staticPlot`: it leaves 3D scenes empty until an export of Plotly's own
    try {{
      await Plotly.newPlot("plot", figure.data, figure.layout, {{ displayModeBar: false }})
      // A formula in the legend gets its size late, which moves the axes but not all that hangs on them
      await Plotly.redraw("plot")
    }} catch (error) {{
      throw {json.dumps(_PLOTLY_ERROR)} + error
    }}
    // 3D scenes draw in the frames after
    for (let frame = 0; frame < 3; frame++) await new Promise(requestAnimationFrame)
  }}
  // Chrome prints no 3D canvas: Plotly's SVG holds it as an image, and inside the page the SVG still finds the font
  async function drawForPrint(figure) {{
    await draw(figure)
    const plot = document.getElementById("plot")
    const {{ width, height }} = figure.layout
    // The export draws anew, once: with the margins measured here nothing moves after it
    const {{ l, r, t, b }} = plot._fullLayout._size
    const layout = {{ ...figure.layout, margin: {{ l, r, t, b, autoexpand: false }} }}
    plot.outerHTML = await Plotly.toImage({{ data: figure.data, layout }}, {{ format: "svg", imageDataOnly: true, width, height }})
  }}
</script>"""


# The drawing's texts come from a model: no script of it runs and nothing is loaded from the network.
_DIAGRAM_PAGE = f"""<!doctype html><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
  content="default-src 'none'; style-src 'unsafe-inline' file:; font-src file:; img-src data:">
<link rel="stylesheet" href="{_KATEX_STYLES.as_uri()}">{_STYLES}
"""


def file_stem(name: str) -> str:
    """*name* as a file name that Markdown links and LaTeX take without quoting."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name).strip("-")[:_MAX_STEM_LENGTH].rstrip("-") or "plot"


async def render(figure: dict[str, Any], image_format: ImageFormat) -> bytes:
    """*figure* as an image of *image_format*."""
    return await asyncio.get_running_loop().run_in_executor(_drawing, _render, figure, image_format)


async def print_diagram(svg: str, width: float, height: float) -> bytes:
    """The drawing *svg* as a PDF page of its size in CSS pixels, each at most `MAX_PRINT_PIXELS`."""
    # A size rounded down would push the last line onto a second page
    size = math.ceil(width), math.ceil(height)
    page = f'{_DIAGRAM_PAGE}<div style="width: {size[0]}px; height: {size[1]}px; overflow: hidden">{svg}</div>'
    fonts = "(document.body.offsetHeight, document.fonts.ready.then(() => null))"
    return await asyncio.get_running_loop().run_in_executor(_drawing, _photograph, page, fonts, "pdf", size)


def _render(figure: dict[str, Any], image_format: ImageFormat) -> bytes:
    if not _MATHJAX.is_file():
        raise PlotImageFailed(f"MathJax is not installed: {_MATHJAX}")
    layout = _dict(figure.get("layout"))
    width, height = _WIDTH, _ROW_HEIGHT * _rows(layout)
    drawn = {"data": figure.get("data", []), "layout": _paper_layout(layout) | {"width": width, "height": height}}
    function = "draw" if image_format == "png" else "drawForPrint"
    try:
        return _photograph(_PLOT_PAGE, f"{function}({json.dumps(drawn)})", image_format, (width, height))
    except PlotImageFailed as error:
        if not str(error).startswith(_PLOTLY_ERROR) or any(cause in str(error) for cause in _LOAD_ERRORS):
            raise
        raise FigureNotDrawable("\n".join([str(error), *_mixed_data(drawn["data"])])) from error


def _mixed_data(traces: list[Any]) -> list[str]:
    """Names the data that mixes numbers and lists, which Python's Plotly lets pass and the browser's fails on."""
    return [
        f"data[{index}].{axis} mixes numbers and lists: make it one flat list of numbers."
        for index, trace in enumerate(traces)
        for axis in ("x", "y", "z")
        if isinstance(values := _dict(trace).get(axis), list)
        and any(isinstance(value, list) for value in values)
        and any(isinstance(value, int | float) for value in values)
    ]


def _photograph(html: str, expression: str, image_format: ImageFormat, size: tuple[int, int]) -> bytes:
    """The page *html* as an image of *size* in CSS pixels, once the script *expression* has run in it."""
    width, height = size

    async def draw() -> bytes:
        with tempfile.TemporaryDirectory(prefix="plot-image-") as folder:
            page = Path(folder) / "plot.html"
            page.write_text(html, encoding="utf-8")
            async with _chrome() as browser:
                tab = await browser.create_tab(page.as_uri())
                await _loaded(tab)
                answer = await _send(tab, "Runtime.evaluate", {"expression": expression, "awaitPromise": True})
                if "exceptionDetails" in answer:
                    raise PlotImageFailed(_reason(answer["exceptionDetails"]))
                if image_format == "png":
                    clip = {"x": 0, "y": 0, "width": width, "height": height, "scale": _PNG_SCALE}
                    image = await _send(tab, "Page.captureScreenshot", {"clip": clip, "captureBeyondViewport": True})
                else:
                    paper = {"paperWidth": width / _CSS_PIXELS_PER_INCH, "paperHeight": height / _CSS_PIXELS_PER_INCH}
                    image = await _send(tab, "Page.printToPDF", paper | {"printBackground": True, "pageRanges": "1"})
                return base64.b64decode(image["data"])

    try:
        return asyncio.run(asyncio.wait_for(draw(), _TIMEOUT_SECONDS))
    except PlotImageFailed:
        raise
    except Exception as error:  # choreographer raises its own and Chrome's errors without a common class
        raise PlotImageFailed(f"The image could not be drawn: {error or type(error).__name__}") from error


@asynccontextmanager
async def _chrome() -> AsyncIterator[choreographer.Browser]:
    """A Chrome that is gone afterwards, also when it never started or no longer answers: it would block later drawings."""
    # Here, so that an environment without it only lacks images: at the top it would keep the backend from starting
    import choreographer

    browser = choreographer.Browser(path=_browser(), headless=True)
    try:
        await browser.open()
        yield browser
    finally:
        try:
            await asyncio.wait_for(browser.close(), _CLOSE_SECONDS)
        except Exception:  # the image is drawn or has failed already: what remains is to end the process
            _logger.warning("Chrome did not close, killing it", exc_info=True)
        process = getattr(browser, "subprocess", None)
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()


async def _loaded(tab: choreographer.Tab) -> None:
    """Return once the page and its scripts have loaded: a command can arrive before them, in the empty page of a new tab."""
    ready = {"expression": "location.protocol === 'file:' && document.readyState === 'complete'"}
    while (await _send(tab, "Runtime.evaluate", ready))["result"].get("value") is not True:
        await asyncio.sleep(0.02)


async def _send(tab: choreographer.Tab, command: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    answer = await tab.send_command(command, params)
    if "error" in answer:
        raise PlotImageFailed(f"{command}: {_dict(answer['error']).get('message')}")
    return answer["result"]


def _reason(details: dict[str, Any]) -> str:
    exception = _dict(details.get("exception"))
    return str(exception.get("description") or exception.get("value") or details.get("text"))


def _browser() -> str:
    configured = os.environ.get("BROWSER_PATH")
    if configured:
        return configured
    installed = [path for path in _BROWSERS.glob("chrome-*/chrome") if path.is_file()]
    if not installed:
        raise PlotImageFailed("No Chrome is installed: run `agent-browser install`.")
    return str(max(installed, key=lambda path: path.stat().st_mtime))


def _dict(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _rows(layout: dict[str, Any]) -> int:
    """How many rows of subplots the figure has."""
    rows = _dict(layout.get("grid")).get("rows")
    if isinstance(rows, int) and rows > 0:
        return min(rows, _MAX_ROWS)
    axes = [_dict(value).get("domain") for key, value in layout.items() if key.startswith("yaxis")]
    scenes = [_dict(_dict(value).get("domain")).get("y") for key, value in layout.items() if _SCENE.fullmatch(key)]
    domains = {str(domain) for domain in (*axes, *scenes) if domain}
    return min(max(1, len(domains)), _MAX_ROWS)


def _paper_layout(layout: dict[str, Any]) -> dict[str, Any]:
    """The layout with the app's light theme on white, without its own size and without images from the network."""
    axis = {"gridcolor": _GRID, "zerolinecolor": _GRID, "linecolor": _GRID}
    themed: dict[str, Any] = {"margin": {"t": 48, "r": 16, "b": 40, "l": 48}, "colorway": _COLORWAY}
    themed |= {key: value for key, value in layout.items() if key not in _SIZING}
    for key in {"xaxis", "yaxis", *(key for key in layout if _AXIS.fullmatch(key))}:
        themed[key] = _dict(layout.get(key)) | axis
    for key in (key for key in layout if _SCENE.fullmatch(key)):
        scene = _dict(layout[key])
        axes = {name: _dict(scene.get(name)) | axis | {"showbackground": False} for name in ("xaxis", "yaxis", "zaxis")}
        themed[key] = {"aspectmode": "cube"} | scene | axes | {"bgcolor": "white"}
    themed["font"] = _dict(layout.get("font")) | {"color": _INK, "family": _FONT, "size": 12}
    themed["paper_bgcolor"] = themed["plot_bgcolor"] = "white"
    images = layout.get("images")
    if isinstance(images, list):
        themed["images"] = [image for image in images if str(_dict(image).get("source", "")).startswith("data:")]
    return themed
