"""Extracts one PDF to markdown and images with MinerU, on this machine or on the server `MINERU_SERVER_URL` names."""

import asyncio
from pathlib import Path
import re
import tempfile
import zipfile

from config import MINERU_SERVER_URL
from lib.foundation.heavy_jobs import run_heavy_job
from lib.foundation.mime import IMAGE_SUFFIXES

# `basic` lacks the vision-language model, which makes it slower and less exact on formulas.
TIER = "standard"
# A hung parse would block every PDF that waits in the background.
PARSE_TIMEOUT_SECONDS = 3600
_IMAGE_LINK = re.compile(r"\]\((images/[^)\s]+)\)")


async def _run_mineru(pdf_path: Path, result: Path) -> None:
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
    """Write the markdown of the zip *result* and the images it shows, numbered in reading order, to *output_dir*."""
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
    """Parse a PDF into `(md_path, images_dir)` under *output_dir*.

    Images are named `<stem>-<padded number>.<ext>`, the markdown links them as `images/<name>`.
    """
    pdf_path = Path(pdf_path)
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.zip"
        await _run_mineru(pdf_path, result)
        return await asyncio.to_thread(_unpack, result, Path(output_dir).resolve(), pdf_path.stem)
