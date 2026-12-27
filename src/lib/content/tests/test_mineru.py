"""`lib.content.mineru` against a stand-in for the MinerU library: the output contract, failures and cancellation."""

import asyncio
from pathlib import Path

import pytest

from lib.content import mineru
from lib.foundation import heavy_jobs
from tests.support.processes import heavy_jobs_libraries_fixture, still_running  # noqa: F401

# argv: parse <pdf> --output <zip> ...
WRITES_RESULT = """
import sys, zipfile
def main():
    assert sys.argv[1] == "parse"
    with zipfile.ZipFile(sys.argv[sys.argv.index("--output") + 1], "w") as z:
        first, second, gone = "![](images/page_10_b.webp)", "![a](images/page_2_a.webp)", "![](images/gone.webp)"
        z.writestr("markdown.md", f"# T\\n{first}\\n{second}\\n{first} {gone}")
        for name in ("page_10_b", "page_2_a", "unused"):
            z.writestr(f"images/{name}.webp", name)
"""


@pytest.fixture
def mineru_kit(heavy_jobs_libraries: Path) -> Path:
    """The module file that stands in for `mineru-kit`, only the heavy jobs' environment holds it."""
    kit = heavy_jobs_libraries / "mineru/kit"
    kit.mkdir(parents=True)
    for package in (kit.parent, kit):
        (package / "__init__.py").touch()
    return kit / "main.py"


async def test_images_shown_are_numbered_in_reading_order(tmp_path: Path, mineru_kit: Path):
    mineru_kit.write_text(WRITES_RESULT)
    md_path, images_dir = await mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out")
    assert md_path == tmp_path / "out" / "paper.md"
    assert md_path.read_text() == (
        "# T\n![](images/paper-1.webp)\n![a](images/paper-2.webp)\n![](images/paper-1.webp) ![](images/gone.webp)"
    )
    assert {p.name: p.read_text() for p in images_dir.iterdir()} == {"paper-1.webp": "page_10_b", "paper-2.webp": "page_2_a"}


async def test_a_failed_parse_reports_the_output(tmp_path: Path, mineru_kit: Path):
    mineru_kit.write_text("def main(): raise ValueError('no such model')")
    with pytest.raises(RuntimeError, match=r"status 1: [\s\S]*no such model"):
        await mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out")


async def test_a_parse_without_a_result_fails(tmp_path: Path, mineru_kit: Path):
    mineru_kit.write_text("def main(): print('nothing written')")
    with pytest.raises(RuntimeError, match="status 0: nothing written"):
        await mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out")


async def test_the_launcher_skips_exit_handlers_and_keeps_the_status(tmp_path: Path, mineru_kit: Path):
    mineru_kit.write_text(
        "import atexit, sys\ndef main():\n    atexit.register(print, 'exit handler ran')\n    print('bad pdf')\n    sys.exit(3)\n"
    )
    with pytest.raises(RuntimeError, match=r"status 3: bad pdf\n$"):
        await mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out")


async def test_a_configured_server_receives_the_pdf(tmp_path: Path, monkeypatch, mineru_kit: Path):
    mineru_kit.write_text("import sys\ndef main():\n    print(*sys.argv[1:])\n    sys.exit(1)")
    monkeypatch.setattr(mineru, "MINERU_SERVER_URL", "http://127.0.0.1:8003/")
    with pytest.raises(RuntimeError, match=r"--remote-url http://127\.0\.0\.1:8003\s"):
        await mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out")


async def test_cancelling_stops_a_running_parse(tmp_path: Path, mineru_kit: Path):
    mineru_kit.write_text(
        f"import pathlib, time\ndef main():\n    pathlib.Path({str(tmp_path / 'started')!r}).touch()\n    time.sleep(60)"
    )
    parse = asyncio.create_task(mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out"))
    async with asyncio.timeout(20):
        while not (tmp_path / "started").exists():
            await asyncio.sleep(0.02)
        heavy_jobs.cancel_jobs()
        with pytest.raises(RuntimeError, match="cancelled"):
            await parse
        with pytest.raises(RuntimeError, match="cancelled"):
            await mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out")


async def test_cancelling_the_caller_ends_the_parse_and_its_children(tmp_path: Path, mineru_kit: Path):
    pids = tmp_path / "pids"
    mineru_kit.write_text(f"""
import os, pathlib, subprocess, time
def main():
    child = subprocess.Popen(["sleep", "60"])
    unfinished = pathlib.Path({str(tmp_path / "pids.part")!r})
    unfinished.write_text(f"{{os.getpid()}} {{child.pid}}")
    unfinished.rename({str(pids)!r})
    time.sleep(60)
""")
    parse = asyncio.create_task(mineru.parse_pdf(tmp_path / "paper.pdf", tmp_path / "out"))
    async with asyncio.timeout(20):
        while not pids.exists():
            await asyncio.sleep(0.02)

    parse.cancel()
    with pytest.raises(asyncio.CancelledError):
        await parse

    assert still_running([int(pid) for pid in pids.read_text().split()], seconds=5) == []
