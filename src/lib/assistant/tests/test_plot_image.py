"""The still image of a figure (`lib.assistant.plot_image`): its layout, and why it could not be drawn. No real Chrome is started."""

from pathlib import Path

import pytest

from lib.assistant import plot_image
from lib.assistant.plot_image import FigureNotDrawable, PlotImageFailed


def test_layout_is_light_and_keeps_what_the_author_set() -> None:
    layout = plot_image._paper_layout({"title": {"text": "Sine"}, "width": 3000, "xaxis2": {"title": "t"}, "paper_bgcolor": "black"})

    assert layout["title"] == {"text": "Sine"}
    assert layout["xaxis2"]["title"] == "t"
    assert layout["paper_bgcolor"] == "white"
    assert "width" not in layout


def test_layout_drops_images_from_the_network() -> None:
    images = [{"source": "http://127.0.0.1:8001/api/secret"}, {"source": "data:image/png;base64,AA=="}]

    assert plot_image._paper_layout({"images": images})["images"] == images[1:]


@pytest.mark.parametrize(
    ("layout", "rows"),
    [
        ({}, 1),
        ({"grid": {"rows": 3}}, 3),
        ({"grid": {"rows": 500}}, 6),
        ({"yaxis": {"domain": [0, 0.4]}, "yaxis2": {"domain": [0.6, 1]}}, 2),
        ({"scene": {"domain": {"y": [0.6, 1]}}, "yaxis": {"domain": [0, 0.4]}}, 2),
    ],
)
def test_height_follows_the_subplot_rows(layout: dict[str, object], rows: int) -> None:
    assert plot_image._rows(layout) == rows


async def test_missing_mathjax_is_an_error_instead_of_raw_formulas(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(plot_image, "_MATHJAX", tmp_path / "missing.js")

    with pytest.raises(PlotImageFailed, match="MathJax"):
        await plot_image.render({"data": []}, "png")


@pytest.mark.parametrize(
    ("name", "stem"), [("Beating waves", "beating-waves"), ("Größe: a/b", "groe-a-b"), ("∑", "plot"), ("a" * 80, "a" * 60)]
)
def test_file_stem_needs_no_quoting_in_markdown_or_latex(name: str, stem: str) -> None:
    assert plot_image.file_stem(name) == stem


async def test_a_browser_that_never_starts_is_gone_after_the_time_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("choreographer")
    pid_file, browser, mathjax = tmp_path / "pid", tmp_path / "chrome", tmp_path / "mathjax.js"
    browser.write_text(f"#!/bin/sh\necho $$ > {pid_file}\nexec sleep 300\n")
    browser.chmod(0o755)
    mathjax.touch()
    monkeypatch.setattr(plot_image, "_MATHJAX", mathjax)
    monkeypatch.setattr(plot_image, "_browser", lambda: str(browser))
    monkeypatch.setattr(plot_image, "_TIMEOUT_SECONDS", 1)
    monkeypatch.setattr(plot_image, "_CLOSE_SECONDS", 0.2)

    with pytest.raises(PlotImageFailed):
        await plot_image.render({"data": []}, "png")

    assert not Path(f"/proc/{pid_file.read_text().strip()}").exists()


@pytest.mark.parametrize(
    ("message", "kind", "hint"),
    [
        ("Plotly fails on this figure: TypeError: null", FigureNotDrawable, "data[1].x mixes numbers and lists"),
        ("Plotly fails on this figure: Error: Map error.", PlotImageFailed, "Map error"),
        ("Plotly fails on this figure: Error: unexpected error while fetching topojson file", PlotImageFailed, "topojson"),
        ("The image could not be drawn: no Chrome", PlotImageFailed, "no Chrome"),
    ],
)
async def test_only_an_error_of_plotly_is_the_fault_of_the_figure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, message: str, kind: type[Exception], hint: str
) -> None:
    def fail(*_: object) -> bytes:
        raise PlotImageFailed(message)

    mathjax = tmp_path / "mathjax.js"
    mathjax.touch()
    monkeypatch.setattr(plot_image, "_MATHJAX", mathjax)
    monkeypatch.setattr(plot_image, "_photograph", fail)
    with pytest.raises(PlotImageFailed) as raised:
        await plot_image.render({"data": [{"x": [1, None]}, {"x": [[1], 2, None]}]}, "png")
    assert type(raised.value) is kind
    assert hint in str(raised.value)
