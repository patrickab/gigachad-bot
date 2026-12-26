"""The MinerU PDF extraction engine.

Owns the parse call: one `mineru-kit parse` process per PDF in the heavy jobs' environment
(``lib.foundation.heavy_jobs``, which also stops the running ones at shutdown). It loads the models itself or,
with ``MINERU_SERVER_URL``, sends the PDF to that server.

This is engine code, not route code. It lives in ``lib`` so the background
extraction queue and the ``files`` route can both drive it without importing
upward from the route layer.
"""

import asyncio
from pathlib import Path
import re
import tempfile
import zipfile

from config import MINERU_SERVER_URL
from lib.foundation.heavy_jobs import run_heavy_job
from lib.foundation.mime import IMAGE_SUFFIXES

# `standard` reads with small models and a vision-language model. `basic`, without the latter, was slower and less exact on
# formulas in our comparison (RTX 3060, 4 PDFs).
TIER = "standard"
# Extractions run one at a time: a hung parse would block every later one.
PARSE_TIMEOUT_SECONDS = 3600
_IMAGE_LINK = re.compile(r"\]\((images/[^)\s]+)\)")


async def _run_mineru(pdf_path: Path, result: Path) -> None:
    """Parse *pdf_path* into the zip *result*."""
    remote = ("--remote-url", MINERU_SERVER_URL.rstrip("/")) if MINERU_SERVER_URL else ()
    await run_heavy_job(
        "parse_pdf.py",
        str(pdf_path),
        *("--output", str(result), "--format", "zip", "--tier", TIER),
        *remote,
        result=result,
        timeout_seconds=PARSE_TIMEOUT_SECONDS,
    )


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
    pdf_path = Path(pdf_path)
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.zip"
        await _run_mineru(pdf_path, result)
        return await asyncio.to_thread(_unpack, result, Path(output_dir).resolve(), pdf_path.stem)
