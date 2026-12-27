"""The still image of a figure (`lib.assistant.plot_image`): its layout, and why it could not be drawn. A real Chrome only
draws in the tests of a draft, which are skipped without one."""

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


@pytest.fixture
def _needs_chrome() -> None:
    pytest.importorskip("choreographer")
    try:
        plot_image._browser()
    except PlotImageFailed as error:
        pytest.skip(str(error))
    if not plot_image._MATHJAX.is_file():
        pytest.skip("MathJax is not installed")


def _png_height(image: bytes) -> int:
    return int.from_bytes(image[20:24])


@pytest.mark.usefixtures("_needs_chrome")
async def test_a_draft_names_texts_that_overlap() -> None:
    annotations = [{"text": text, "x": 1, "y": 1, "showarrow": False} for text in ("first", "second")]

    _, notes = await plot_image.draft({"data": [{"y": [1, 1, 1]}], "layout": {"annotations": annotations}})

    assert notes == ['"first" overlaps "second".']


@pytest.mark.usefixtures("_needs_chrome")
async def test_cut_off_texts_share_one_note_and_leave_room_for_the_others() -> None:
    annotations = [{"text": text, "x": 1, "y": 1, "showarrow": False} for text in ("first", "second")]
    layout = {"annotations": annotations, "margin": {"l": 0, "r": 0, "t": 0, "b": 0, "autoexpand": False}}

    _, notes = await plot_image.draft({"data": [{"y": [1, 2, 1, 2]}], "layout": layout})

    assert notes[0].endswith(" more are cut off at the edge.")
    assert '"first" overlaps "second".' in notes[1:]


@pytest.mark.usefixtures("_needs_chrome")
async def test_a_draft_with_hundreds_of_overlapping_labels_is_drawn_in_time() -> None:
    labels = [f"word{index}" for index in range(1200)]
    trace = {"mode": "markers+text", "text": labels, "x": [i % 40 for i in range(1200)], "y": [i % 30 for i in range(1200)]}

    image, notes = await plot_image.draft({"data": [trace]})

    assert image
    assert len(notes) == plot_image._MAX_NOTES
    assert max(map(len, notes)) < 200


@pytest.mark.usefixtures("_needs_chrome")
async def test_a_draft_ignores_labels_clipped_outside_the_axis_range() -> None:
    texts = ["seen", "also seen", "far", "farther", "left"]
    trace = {"mode": "markers+text", "x": [1, 1, 50, 50, -40], "y": [1, 1, 1, 1, 2], "text": texts}

    _, notes = await plot_image.draft({"data": [trace], "layout": {"xaxis": {"range": [0, 3]}}})

    assert notes == ['"seen" overlaps "also seen".']


@pytest.mark.usefixtures("_needs_chrome")
async def test_a_draft_shows_the_slider_elsewhere_and_what_goes_wrong_there() -> None:
    steps = [
        {"label": "a", "method": "restyle", "args": [{"y": [[1, 2]]}]},
        {"label": "b", "method": "restyle", "args": [{"y": [[2, 1]]}]},
        {"label": "c", "method": "animate", "args": [["missing"], {}]},
    ]
    figure = {"data": [{"y": [1, 2]}], "layout": {"sliders": [{"steps": steps}]}}

    plain, _ = await plot_image.draft({"data": figure["data"]})
    image, notes = await plot_image.draft(figure)

    assert _png_height(image) > _png_height(plain) * 1.5
    assert notes == ["Slider at c: Plotly fails there: its frame does not exist"]
