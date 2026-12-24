"""`lib.mineru` against a stand-in for `mineru-kit parse`: the output contract, failures and cancellation."""

import asyncio
from pathlib import Path
import sys

import pytest

from lib import mineru

# argv: <pdf> --output <zip> ...
WRITES_RESULT = """
import sys, zipfile
with zipfile.ZipFile(sys.argv[sys.argv.index("--output") + 1], "w") as z:
    first, second, gone = "![](images/page_10_b.webp)", "![a](images/page_2_a.webp)", "![](images/gone.webp)"
    z.writestr("markdown.md", f"# T\\n{first}\\n{second}\\n{first} {gone}")
    for name in ("page_10_b", "page_2_a", "unused"):
        z.writestr(f"images/{name}.webp", name)
print(sys.argv[1:])
"""


@pytest.fixture(autouse=True)
def _not_cancelled():
    mineru.reset_cancel()
    yield
    mineru.reset_cancel()


def stand_in(monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    monkeypatch.setattr(mineru, "_MINERU_KIT", (sys.executable, "-c", script))


async def test_images_shown_are_numbered_in_reading_order(tmp_path: Path, monkeypatch):
    stand_in(monkeypatch, WRITES_RESULT)
    md_path, images_dir = await mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out")
    assert md_path == tmp_path / "out" / "paper.md"
    assert md_path.read_text() == (
        "# T\n![](images/paper-1.webp)\n![a](images/paper-2.webp)\n![](images/paper-1.webp) ![](images/gone.webp)"
    )
    assert {p.name: p.read_text() for p in images_dir.iterdir()} == {"paper-1.webp": "page_10_b", "paper-2.webp": "page_2_a"}


async def test_a_failed_parse_reports_the_output(tmp_path: Path, monkeypatch):
    stand_in(monkeypatch, "import sys; sys.exit('no such model')")
    with pytest.raises(RuntimeError, match="status 1: no such model"):
        await mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out")


async def test_the_launcher_skips_exit_handlers_and_keeps_the_status(tmp_path: Path, monkeypatch):
    kit = tmp_path / "mineru" / "kit"
    kit.mkdir(parents=True)
    for package in (kit.parent, kit):
        (package / "__init__.py").touch()
    (kit / "main.py").write_text(
        "import atexit, sys\ndef main():\n    atexit.register(print, 'exit handler ran')\n    print('bad pdf')\n    sys.exit(3)\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    with pytest.raises(RuntimeError, match=r"status 3: bad pdf\n$"):
        await mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out")


async def test_a_configured_server_receives_the_pdf(tmp_path: Path, monkeypatch):
    stand_in(monkeypatch, "import sys; sys.exit(' '.join(sys.argv[1:]))")
    monkeypatch.setattr(mineru, "MINERU_SERVER_URL", "http://127.0.0.1:8003/")
    with pytest.raises(RuntimeError, match=r"--remote-url http://127\.0\.0\.1:8003\s"):
        await mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out")


async def test_cancelling_stops_a_running_parse(tmp_path: Path, monkeypatch):
    stand_in(monkeypatch, f"import pathlib, time; pathlib.Path({str(tmp_path / 'started')!r}).touch(); time.sleep(60)")
    parse = asyncio.create_task(mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out"))
    async with asyncio.timeout(20):
        while not (tmp_path / "started").exists():
            await asyncio.sleep(0.02)
        mineru.cancel_parses()
        with pytest.raises(RuntimeError, match="cancelled"):
            await parse
    assert not mineru._active_parses
