"""The MinerU PDF extraction engine.

Owns the parse call: one `mineru-kit parse` process per PDF, which loads the models itself or, with
``MINERU_SERVER_URL``, sends the PDF to that server. Also keeps the running processes so shutdown can stop
them, and a cancel flag the batch parsers poll between files.

This is engine code, not route code. It lives in ``lib`` so the background
extraction queue and the ``files`` route can both drive it without importing
upward from the route layer.
"""

import asyncio
import contextlib
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import threading
import zipfile

from config import MINERU_SERVER_URL
from lib.mime import IMAGE_SUFFIXES
from lib.process_owner import owned_environment

# `standard` reads with small models and a vision-language model. `basic`, without the latter, was slower and less exact on
# formulas in our comparison (RTX 3060, 4 PDFs).
TIER = "standard"
# Extractions run one at a time: a hung parse would block every later one.
PARSE_TIMEOUT_SECONDS = 3600
# `mineru-kit`, ended without the C library's exit handlers: the graphics driver may still compile shaders in its own
# threads by then, and crashed on the memory those handlers free, after a complete parse.
_LAUNCHER = """
import os, sys
from mineru.kit.main import main
try:
    main()
except SystemExit as end:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(end.code or 0)
"""
_MINERU_KIT = (sys.executable, "-c", _LAUNCHER, "parse")
_IMAGE_LINK = re.compile(r"\]\((images/[^)\s]+)\)")

# Process groups of the running parses, by their leader's pid.
_active_parses: set[int] = set()
_active_parses_lock = threading.Lock()
_cancel_event = threading.Event()


def _kill(group: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(group, signal.SIGKILL)


def cancel_parses() -> None:
    """Set the cancel flag and stop every running parse."""
    _cancel_event.set()
    with _active_parses_lock:
        for group in _active_parses:
            _kill(group)


def reset_cancel() -> None:
    _cancel_event.clear()


def should_cancel() -> bool:
    """True once shutdown has requested cancellation of running parses."""
    return _cancel_event.is_set()


async def _run_mineru(pdf_path: Path, result: Path) -> None:
    """Parse *pdf_path* into the zip *result*, raises with the end of MinerU's output when it fails."""
    remote = ("--remote-url", MINERU_SERVER_URL.rstrip("/")) if MINERU_SERVER_URL else ()
    process = await asyncio.create_subprocess_exec(
        *_MINERU_KIT,
        str(pdf_path),
        *("--output", str(result), "--format", "zip", "--tier", TIER),
        *remote,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=owned_environment(os.environ),
        start_new_session=True,
    )
    with _active_parses_lock:
        _active_parses.add(process.pid)
        if should_cancel():  # shutdown came while the process started
            _kill(process.pid)
    try:
        async with asyncio.timeout(PARSE_TIMEOUT_SECONDS):
            output, _ = await process.communicate()
    finally:
        with _active_parses_lock:
            _active_parses.discard(process.pid)
            _kill(process.pid)
    if should_cancel():
        raise RuntimeError("MinerU parse cancelled")
    if process.returncode or not result.is_file():
        raise RuntimeError(f"MinerU failed with status {process.returncode}: {output.decode(errors='replace')[-2000:]}")


def _unpack(result: Path, output_dir: Path, stem: str) -> tuple[Path, Path]:
    """Write the Markdown of *result* and the images it shows to *output_dir*, numbered in reading order."""
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(result) as archive:
        markdown = archive.read("markdown.md").decode("utf-8")
        members = {name for name in archive.namelist() if Path(name).suffix.lower() in IMAGE_SUFFIXES}
        shown = [name for name in dict.fromkeys(_IMAGE_LINK.findall(markdown)) if name in members]
        width = len(str(len(shown)))
        names = {name: f"{stem}-{index:0{width}d}{Path(name).suffix.lower()}" for index, name in enumerate(shown, start=1)}
        for name, new_name in names.items():
            (images_dir / new_name).write_bytes(archive.read(name))
    markdown = _IMAGE_LINK.sub(lambda link: f"](images/{names[link[1]]})" if link[1] in names else link[0], markdown)
    md_path = output_dir / f"{stem}.md"
    md_path.write_text(markdown, encoding="utf-8")
    return md_path, images_dir


async def parse_pdf(pdf_path: str | Path, output_dir: str | Path) -> tuple[Path, Path]:
    """Parse a PDF with MinerU into ``(md_path, images_dir)`` under *output_dir*.

    - Always runs MinerU, the per-user Postgres asset is the only extraction cache
    - Images are named ``<stem>-<padded>.<ext>``, the Markdown links them as ``images/<name>``
    """
    if should_cancel():
        raise RuntimeError("MinerU parse cancelled")
    pdf_path = Path(pdf_path)
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.zip"
        await _run_mineru(pdf_path, result)
        return await asyncio.to_thread(_unpack, result, Path(output_dir).resolve(), pdf_path.stem)
