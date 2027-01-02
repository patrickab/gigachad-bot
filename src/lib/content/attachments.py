"""Chat attachments: uploads, parsed to markdown on demand, and mounted files and project PDFs as live references.

Each attached PDF is also kept in the user's PDF library.
"""

import asyncio
import logging
from pathlib import Path, PurePosixPath
import tempfile
from typing import Literal

from pydantic import BaseModel

from lib.content import extract_queue
from lib.content.attachment_materialize import (
    OnMarkdown,
    cached_markdown,
    extraction_lock,
    is_library_pdf,
    materialize,
    replace_library_pdf,
    store_library_output,
    sync_library_pdf,
)
from lib.content.mineru import parse_pdf
from lib.foundation.file_lock import file_lock
from lib.foundation.heavy_jobs import HeavyJobsEnvironmentError, should_cancel
from lib.foundation.mime import mime_for
from lib.storage.asset_store import AssetStore
from lib.storage.data_store import StorageNotFoundError, validate_key
from lib.storage.storage_namespace import chat_upload_prefix, library_pdf

log = logging.getLogger(__name__)

AttachmentKind = Literal["pdf", "image", "text", "other"]

_TEXT_EXTS = {".csv", ".json", ".yaml", ".yml", ".xml", ".toml", ".ini", ".cfg", ".conf", ".log", ".md", ".rst", ".svg"}


class AttachResult(BaseModel):
    name: str
    mime: str
    # Where the content is read again. Not set for uploads.
    path: str | None = None
    content: str | None = None
    parsedMd: str | None = None
    # The PDF has no markdown because its extraction failed, for a live reference within the last minutes.
    extractionFailed: bool = False
    # What the user can do about it, when the cause is not the PDF.
    extractionAdvice: str | None = None


def decode_text(content: bytes) -> str | None:
    """None when *content* is not UTF-8."""
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return None


def read_text_or_none(path: Path) -> str | None:
    """None when *path* is not UTF-8."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def kind_of(name: str, mime: str = "") -> AttachmentKind:
    """The kind of an attachment by its *mime* and suffix. An image is only known by its *mime*."""
    suffix = Path(name).suffix.lower()
    if mime == "application/pdf" or (not mime and suffix == ".pdf"):
        return "pdf"
    if mime.startswith("image/"):
        return "image"
    if mime.startswith("text/") or suffix in _TEXT_EXTS:
        return "text"
    return "other"


def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None:
    """Store a PDF in the library and return its markdown, or None and its extraction is queued.

    *on_markdown* receives the markdown now or after the extraction.
    """
    sha256 = sync_library_pdf(assets, name, content)
    return materialize(name, sha256, assets, on_markdown=on_markdown)


def _add_markdown(assets: AssetStore, result: AttachResult, sha256: str) -> None:
    """Fill in the markdown of the library PDF *result* names, or why it has none. Queues a missing extraction."""
    result.parsedMd = materialize(result.name, sha256, assets)
    failure = extract_queue.current_failure(result.name, sha256) if result.parsedMd is None else None
    if failure is not None:
        result.extractionFailed = True
        result.extractionAdvice = failure.advice


def attach_host_file(assets: AssetStore, file: Path) -> AttachResult:
    """A mounted *file* as a live reference: a PDF with its markdown if extracted, anything else with its text if UTF-8."""
    result = AttachResult(name=file.name, mime=mime_for(file), path=str(file))
    if kind_of(file.name) == "pdf":
        _add_markdown(assets, result, sync_library_pdf(assets, file.name, file.read_bytes()))
    else:
        result.content = read_text_or_none(file)
    return result


def attach_project_pdf(assets: AssetStore, key: str, content: bytes) -> AttachResult:
    """The project PDF *key*, whose bytes are *content*, as a live reference with its markdown if extracted."""
    result = AttachResult(name=PurePosixPath(key).name, mime=mime_for(key), path=key)
    _add_markdown(assets, result, sync_library_pdf(assets, result.name, content))
    return result


def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult:
    """The library PDF at *path* (`PDFs/<name>`, as older chats name it). Raises `StorageNotFoundError` when it is gone."""
    name = Path(path).name
    key = library_pdf(name)
    stored = assets.stat(key)
    if stored is None:
        raise StorageNotFoundError(key)
    result = AttachResult(name=name, mime=mime_for(path), path=key)
    _add_markdown(assets, result, stored.sha256)
    return result


# Uploads sent together must not find the same free name. One lock for all chats, as they share the PDF library.
_STORE_LOCK = "chat-uploads"


class ChatUploads:
    """The files uploaded into one chat. A filename that leaves the chat's folder raises `InvalidStorageKey`."""

    def __init__(self, assets: AssetStore, chat_id: str, slug: str | None = None) -> None:
        self._assets = assets
        self._prefix = chat_upload_prefix(chat_id, slug)

    def _key(self, filename: str) -> str:
        return validate_key(f"{self._prefix}/{filename}")

    def _taken_names(self) -> set[str]:
        return {PurePosixPath(asset.logical_path).name for asset in self._assets.list(self._prefix)}

    def _free_name(self, filename: str) -> str:
        """*filename*, or the first free `stem (N).suffix` when it is taken."""
        taken = self._taken_names()
        if filename not in taken:
            return filename
        stem, suffix = Path(filename).stem, Path(filename).suffix
        n = 1
        while f"{stem} ({n}){suffix}" in taken:
            n += 1
        return f"{stem} ({n}){suffix}"

    def _image_name(self, filename: str) -> str:
        """`img-NN` with *filename*'s suffix, NN unused by any upload of the chat, whatever its suffix."""
        used_stems = {PurePosixPath(name).stem for name in self._taken_names()}
        index = 1
        while f"img-{index:02d}" in used_stems:
            index += 1
        return f"img-{index:02d}{Path(filename).suffix.lower()}"

    def store(self, filename: str, content: bytes, mime: str, *, overwrite: bool) -> AttachResult:
        """Store an upload and return the name it got, with the content of a text file.

        Unless *overwrite*, an image is named `img-NN` and any other file gets a free name. A PDF also enters the library.
        """
        with file_lock(_STORE_LOCK):
            return self._store(filename, content, mime, overwrite=overwrite)

    def _store(self, filename: str, content: bytes, mime: str, *, overwrite: bool) -> AttachResult:
        if overwrite:
            name = filename
        elif kind_of(filename, mime) == "image":
            name = self._image_name(filename)
        else:
            name = self._free_name(filename)
        kind = kind_of(name, mime)
        self._assets.write("upload", self._key(name), content, mime=mime)
        result = AttachResult(name=name, mime=mime)
        if kind == "text":
            result.content = decode_text(content)
        elif kind == "pdf":
            replace_library_pdf(self._assets, name, content)
        return result

    async def parse(self, filenames: list[str]) -> list[AttachResult]:
        """The uploads with their markdown, extracted now where missing. Ends early, with fewer results, when the backend stops."""
        results: list[AttachResult] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            work = Path(tmpdir)
            for filename in filenames:
                if should_cancel():
                    log.info("Parse cancelled, stopping batch")
                    break
                results.append(await self._parse_one(filename, work))
        return results

    async def _parse_one(self, filename: str, work: Path) -> AttachResult:
        read = await asyncio.to_thread(self._read_parsed, filename, work)
        if isinstance(read, AttachResult):
            return read
        async with extract_queue.parse_lock():
            return await self._parse_locked(filename, work)

    async def _parse_locked(self, filename: str, work: Path) -> AttachResult:
        # Read again: the PDF may have been extracted while this request waited for the lock.
        read = await asyncio.to_thread(self._read_parsed, filename, work)
        if isinstance(read, AttachResult):
            return read
        try:
            md_path, images_dir = await parse_pdf(read, work / "mineru")
        except HeavyJobsEnvironmentError as error:
            log.warning("MinerU parse of %s could not start: %s", filename, error)
            return AttachResult(name=filename, mime=mime_for(filename), extractionFailed=True, extractionAdvice=str(error))
        except Exception:
            log.exception("MinerU parse failed for %s", filename)
            return AttachResult(name=filename, mime=mime_for(filename), extractionFailed=True)
        return await asyncio.to_thread(self._store_parsed, filename, read, md_path, images_dir)

    def _read_parsed(self, filename: str, work: Path) -> AttachResult | Path:
        """The upload's result, or its PDF written into *work* when that is still to be parsed."""
        mime = mime_for(filename)
        try:
            asset = self._assets.read(self._key(filename))
        except StorageNotFoundError:
            return AttachResult(name=filename, mime=mime)
        content = asset.content or b""
        kind = kind_of(filename)
        if kind != "pdf":
            return AttachResult(name=filename, mime=mime, parsedMd=decode_text(content) if kind == "text" else None)
        # Another chat may have replaced the library's PDF of this name: its text is not this upload's.
        is_in_library = is_library_pdf(self._assets, filename, content)
        parsed_md = cached_markdown(self._assets, filename) if is_in_library else None
        if parsed_md is not None:
            return AttachResult(name=filename, mime=mime, parsedMd=parsed_md)
        pdf_path = work / Path(filename).name
        pdf_path.write_bytes(content)
        return pdf_path

    def _store_parsed(self, filename: str, pdf_path: Path, md_path: Path, images_dir: Path) -> AttachResult:
        content = pdf_path.read_bytes()
        with extraction_lock(filename):
            if is_library_pdf(self._assets, filename, content):
                store_library_output(self._assets, pdf_path.stem, md_path, images_dir)
        return AttachResult(name=filename, mime=mime_for(filename), parsedMd=md_path.read_text(encoding="utf-8"))

    def stored_key(self, filename: str) -> str | None:
        key = self._key(filename)
        return key if self._assets.stat(key) else None
