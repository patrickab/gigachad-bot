"""Tests of the way between PDF points and source lines, with real and faked synctex output.

The real output comes from two documents, each built once for the module: an article and a beamer deck, whose build takes
seconds. A test of its own slides adds a file to the deck.
"""

from dataclasses import dataclass
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import pytest

from backend.identity import get_request_identity
from backend.routes import latex as latex_route
from backend.routes.deps import get_file_roots, get_user_scope
from lib.host_files import synctex
from tests.support.file_roots import mounted_roots
from tests.support.latex import document_fixture, scope_fixture, tex_client_fixture, vault_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client
from tests.support.scope import RecordingScope
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401
from tests.test_latex import write_files

SYNCTEX_DOCUMENT = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "First page text.\n"
    "\\newpage\n"
    "\\input{sections/chapter}\n"
    "\\newpage\n"
    "\\input{../../elsewhere/aside}\n"
    "\\end{document}\n"
)
# A point on the first text line of a page of an article
TOP_LINE = {"x": 150, "y": 130}
needs_synctex = pytest.mark.skipif(
    not all(shutil.which(name) for name in ("latexmk", "pdflatex", "synctex")), reason="needs latexmk, pdflatex and synctex",
)


@dataclass(frozen=True)
class BuiltDocument:
    """The `main.tex` of a built document, and a client whose only mount holds it."""

    client: TestClient
    root: Path


def build_document(vault: Path, files: dict[str, str]) -> BuiltDocument:
    """Write *files* to *vault* and build its `main.tex`."""
    write_files(vault, files)
    root = vault / "main.tex"
    overrides = {
        get_request_identity: request_identity(),
        get_file_roots: mounted_roots(vault),
        get_user_scope: RecordingScope(),
    }
    client = route_client(latex_route.router, overrides=overrides)
    assert client.post("/api/latex/build", json={"path": str(root)}).json()["ok"] is True
    return BuiltDocument(client, root)


@pytest.fixture(scope="module")
def article(tmp_path_factory) -> BuiltDocument:
    folder = tmp_path_factory.mktemp("article")
    write_files(folder, {"elsewhere/aside.tex": "Third page text.\n"})
    vault = folder / "vault" / "paper"
    return build_document(vault, {"main.tex": SYNCTEX_DOCUMENT, "sections/chapter.tex": "Second page text.\n"})


@needs_synctex
def test_synctex_maps_a_pdf_point_to_the_source_line_of_the_root_or_an_input_file(article):
    root = article.root

    def source_of(page: int):
        return article.client.post("/api/latex/synctex", json={"path": str(root), "page": page, **TOP_LINE})

    assert source_of(1).json() == {"path": str(root), "line": 3, "column": 0}
    assert source_of(2).json() == {"path": str(root.parent / "sections" / "chapter.tex"), "line": 1, "column": 0}
    assert source_of(3).status_code == 403
    assert source_of(4).status_code == 404


@needs_synctex
def test_synctex_view_maps_a_source_line_to_the_top_left_of_its_text_on_its_page(article):
    root = article.root

    def spot_of(file: Path, line: int):
        return article.client.post("/api/latex/synctex/view", json={"path": str(root), "file": str(file), "line": line})

    second = spot_of(root.parent / "sections" / "chapter.tex", 1).json()
    assert second["page"] == 2
    # The first text line of an article page: the 1in margin plus the header, above the line that `TOP_LINE` clicks
    assert 100 < second["x"] < 160 and 100 < second["y"] < TOP_LINE["y"]
    assert spot_of(root, 3).json()["page"] == 1
    assert spot_of(root.parents[2] / "elsewhere" / "aside.tex", 1).status_code == 403


def test_synctex_routes_answer_404_before_a_build_and_503_without_synctex(tex_client, document, monkeypatch):
    def edit():
        return tex_client.post("/api/latex/synctex", json={"path": str(document), "page": 1, "x": 10, "y": 10})

    def view():
        return tex_client.post("/api/latex/synctex/view", json={"path": str(document), "file": str(document), "line": 1})

    monkeypatch.setattr(synctex.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert edit().status_code == view().status_code == 404
    assert tex_client.post("/api/latex/synctex/slide", json={"path": str(document), "page": 1}).status_code == 404
    monkeypatch.setattr(synctex.shutil, "which", lambda name: None)
    for response in (edit(), view()):
        assert response.status_code == 503
        assert "synctex" in response.json()["detail"]


DECK = (
    "\\documentclass{beamer}\n"
    "\\newcommand{\\hl}[1]{#1}\n"
    "\\AtBeginSection[]{\\begin{frame}\\sectionpage\\end{frame}}\n"
    "\\begin{document}\n"
    "\\begin{frame}{Agenda}\\tableofcontents\\end{frame}\n"
    "\\begin{frame}{Steps}\n"
    "First \\pause second\n"
    "\\end{frame}\n"
    "\n"
    "\\section{Chapter}\n"
    "% the first step\n"
    "\\subsection{Step}\n"
    "\n"
    "\\input{slides/more}\n"
    "\\input{slides/words}\n"
    "\\input{slides/two_frames}\n"
    "\\end{document}\n"
)
MORE_SLIDES = "\\begin{frame}{More}\nBody\n\\end{frame}\n"
WORDS_SLIDE = (
    "\\begin{frame}{Title}\n"
    "First body line.\n"
    "\n"
    "Second \\the\\year{} café and the body of the slide.\n"
    "\n"
    "Third body paragraph.\n"
    "\\end{frame}\n"
)
# A point on "Second", which SyncTeX puts on `\end{frame}` like the rest of the frame body
SECOND_WORD = {"page": 6, "x": 40, "y": 128}
TWO_FRAMES = (
    "\\begin{frame}{Results}\n"
    "Growth doubled this quarter.\n"
    "\\end{frame}\n"
    "\\begin{frame}{Method}\n"
    "We measure \\hl{weekly} samples. % \\begin{frame} commented\n"
    "Then we plot them.\n"
    "\\end{frame}\n"
)


@pytest.fixture(scope="module")
def deck(tmp_path_factory) -> BuiltDocument:
    """Pages 1 to 4 come from `main.tex`, 5 from `slides/more.tex`, 6 from `words.tex`, 7 and 8 from `two_frames.tex`."""
    slides = {"slides/more.tex": MORE_SLIDES, "slides/words.tex": WORDS_SLIDE, "slides/two_frames.tex": TWO_FRAMES}
    return build_document(tmp_path_factory.mktemp("deck"), {"main.tex": DECK, **slides})


@needs_synctex
def test_synctex_finds_the_clicked_word_in_a_beamer_frame(deck):
    def source_of(**word: str | int) -> dict:
        return deck.client.post("/api/latex/synctex", json={"path": str(deck.root), **SECOND_WORD, **word}).json()

    assert source_of() == {"path": str(deck.root.parent / "slides" / "words.tex"), "line": 7, "column": 0}
    assert source_of(word="Second")["line"] == 4
    # The "h" of the second "the" the slide shows: `\the` is a command, "é" two bytes
    text = WORDS_SLIDE.splitlines()[3]
    clicked = source_of(word="the", offset=1, occurrence=1)
    assert (clicked["line"], clicked["column"]) == (4, len(text[:text.index("the slide") + 1].encode()))


WORDS_LINE = "\\point{Other notes}{What to see in the first state, the theme.} % the end"
UTF8_LINE = "\\the\\year{} Café — the state"


@pytest.mark.parametrize(("line", "word", "offset", "occurrence", "column"), [
    pytest.param(WORDS_LINE, "the", 1, 0, WORDS_LINE.index("the first") + 1, id="not-inside-another-word"),
    pytest.param(WORDS_LINE, "the", 2, 1, WORDS_LINE.index("the theme") + 2, id="second-occurrence"),
    pytest.param(WORDS_LINE, "the", 0, 7, WORDS_LINE.index("the theme"), id="past-the-last-occurrence-not-in-the-comment"),
    pytest.param(WORDS_LINE, "theme", 9, 0, WORDS_LINE.index("theme.") + 4, id="offset-past-the-word-stays-on-its-last-letter"),
    pytest.param(WORDS_LINE, "point", 0, 0, 0, id="command-name-holds-no-word"),
    pytest.param(WORDS_LINE, "what", 0, 0, WORDS_LINE.index("What"), id="another-case"),
    pytest.param(WORDS_LINE, "absent", 3, 0, 0, id="absent"),
    pytest.param(
        UTF8_LINE, "the", 1, 0, len(UTF8_LINE[:UTF8_LINE.index("the state") + 1].encode()),
        id="utf8-bytes-past-a-command-of-the-same-name",
    ),
    pytest.param(UTF8_LINE, "state", 0, 0, len(UTF8_LINE.encode()) - len("state"), id="utf8-bytes"),
])
def test_the_clicked_character_gives_the_byte_column_of_its_word_on_the_source_line(line, word, offset, occurrence, column):
    assert synctex.word_column(line, word, offset, occurrence) == column


ONE_FRAME = "\\begin{frame}{Other notes}\n\\theoremstyle{plain}\nWhat to see in the first state.\n\\end{frame}\n"
FRAMES = (
    "\\begin{frame}{Results}\n"
    "The plot shows growth.\n"
    "\\end{frame}\n"
    "\\begin{frame}{Method}\n"
    "We measure growth weekly.\n"
    "% \\begin{frame} left over\n"
    "Then we plot it.\n"
    "\\end{frame}\n"
    "Closing words.\n"
)


@pytest.mark.parametrize(("text", "synctex_line", "word", "line"), [
    # SyncTeX answers the frame's `\end{frame}` line for all of its body
    pytest.param(ONE_FRAME, 4, "the", 3, id="whole-word-before-part-of-a-word"),
    pytest.param(ONE_FRAME, 4, "oth", 1, id="part-of-a-word"),
    pytest.param(FRAMES, 8, "measure", 5, id="past-a-commented-out-frame-start"),
    pytest.param(FRAMES, 8, "plot", 7, id="also-in-the-frame-before"),
    pytest.param(FRAMES, 8, "then", 7, id="another-case"),
    pytest.param(FRAMES, 8, "shows", 8, id="only-in-the-frame-before"),
    pytest.param(FRAMES, 8, "absent", 8, id="absent"),
    pytest.param(FRAMES, 9, "plot", 9, id="line-after-the-frames"),
    pytest.param("\\section{Intro}\nFirst words.\nMore words.\n", 3, "First", 3, id="text-without-frames"),
])
def test_the_clicked_word_picks_its_own_line_of_the_enclosing_frame_only(text, synctex_line, word, line):
    assert synctex.refine_line(text, synctex_line, word) == line


@needs_synctex
def test_synctex_view_puts_a_line_inside_a_beamer_frame_on_the_page_of_its_frame(deck):
    file = deck.root.parent / "slides" / "two_frames.tex"

    def spot_of(line: int):
        body = {"path": str(deck.root), "file": str(file), "line": line}
        return deck.client.post("/api/latex/synctex/view", json=body).json()

    def page_and_words(line: int) -> tuple[int, list[str]]:
        spot = spot_of(line)
        return spot["page"], spot["words"]

    # SyncTeX alone answers the frame before for a line of a frame body, which beamer reads as an argument
    assert page_and_words(2) == (7, ["Growth", "doubled", "this", "quarter"])
    assert page_and_words(5) == (8, ["measure", "weekly", "samples"])
    assert page_and_words(6) == (8, ["Then", "plot", "them"])
    assert page_and_words(7) == (8, [])


@pytest.mark.parametrize(("line", "words"), [
    ("We measure \\hl{weekly} samples. % plot later", ["measure", "weekly", "samples"]),
    ("\\item[\\textbf{Note}] \\textcolor{red}{Growth} beats \\emph{last} year", ["Growth", "beats", "last", "year"]),
    ("\\begin{frame}[fragile]{Results} see \\ref{tab:main}", ["Results"]),
    ("\\includegraphics[width=0.5\\textwidth]{figures/plot.png} where $area = width$", ["where"]),
    ("data data again, \\only<2>{again} 50\\% done", ["data", "again", "done"]),
    (
        "one two three four five six seven eight nine eleven twelve thirteen",
        ["three", "four", "five", "seven", "eight", "nine", "eleven", "twelve"],
    ),
])
def test_a_line_typesets_its_plain_words_without_commands_options_or_comments(line, words):
    assert synctex.line_words(line) == words


@needs_synctex
def test_the_slide_end_of_a_page_is_its_frames_end_or_the_headings_of_a_chapter_slide(deck):
    root = deck.root

    def end_of(page: int):
        response = deck.client.post("/api/latex/synctex/slide", json={"path": str(root), "page": page})
        return response.json() if response.status_code == 200 else response.status_code

    assert end_of(1) == {"path": str(root), "line": 5}  # the agenda, not the `.toc` it reads
    assert end_of(2) == end_of(3) == {"path": str(root), "line": 8}  # both overlays of one frame
    assert end_of(4) == {"path": str(root), "line": 12}  # the chapter slide, past its subsection
    assert end_of(5) == {"path": str(root.parent / "slides" / "more.tex"), "line": 3}
    assert end_of(9) == 404
