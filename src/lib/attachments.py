"""Chat attachments: uploads with their parsed-markdown sidecars, mounted files and project PDFs as live references.

PDFs also go into the shared library (``attachment_materialize``), which caches their MinerU markdown.
"""

import asyncio
import hashlib
import logging
from pathlib import Path, PurePosixPath
import tempfile
import threading
from typing import Literal

from pydantic import BaseModel

from lib import extract_queue
from lib.asset_store import AssetStore
from lib.attachment_materialize import (
    OnMarkdown,
    is_library_pdf,
    materialize,
    replace_library_pdf,
    store_library_output,
    sync_library_pdf,
)
from lib.data_store import StorageNotFoundError, validate_key
from lib.mime import mime_for
from lib.mineru import parse_pdf, should_cancel
from lib.storage_namespace import chat_upload_prefix, library_pdf

log = logging.getLogger(__name__)

AttachmentKind = Literal["pdf", "image", "text", "other"]

_TEXT_EXTS = {".csv", ".json", ".yaml", ".yml", ".xml", ".toml", ".ini", ".cfg", ".conf", ".log", ".md", ".rst", ".svg"}


class AttachResult(BaseModel):
    name: str
    mime: str
    # Set by file-root attaches only, stored on the Attachment and used to re-read content
    path: str | None = None
    content: str | None = None
    parsedMd: str | None = None
    # Set by file-root attaches only: the PDF has no markdown because its extraction failed recently
    extractionFailed: bool = False


def decode_text(content: bytes) -> str | None:
    """The UTF-8 text of *content*, `None` when it is not valid UTF-8."""
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return None


def read_text_or_none(path: Path) -> str | None:
    """The UTF-8 text of *path* (universal newlines), `None` when it is not valid UTF-8."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def kind_of(name: str, mime: str = "") -> AttachmentKind:
    """What an attachment is, by *mime* when given, else by the suffix of *name* alone."""
    suffix = Path(name).suffix.lower()
    if mime == "application/pdf" or (not mime and suffix == ".pdf"):
        return "pdf"
    if mime.startswith("image/"):
        return "image"
    if mime.startswith("text/") or suffix in _TEXT_EXTS:
        return "text"
    return "other"


def sync_pdf(assets: AssetStore, name: str, content: bytes, on_markdown: OnMarkdown | None = None) -> str | None:
    """Sync a PDF into the shared library and queue its extraction, returning the parsed markdown when already cached.

    *on_markdown* receives the markdown once it is cached, see `materialize`.
    """
    sha256 = sync_library_pdf(assets, name, content)
    return materialize(name, sha256, assets, enqueue_on_miss=True, on_markdown=on_markdown)


def _add_markdown(assets: AssetStore, result: AttachResult, sha256: str) -> None:
    """Fill in the cached markdown of the library PDF *result* names, else queue its extraction unless that failed recently."""
    result.parsedMd = materialize(result.name, sha256, assets, enqueue_on_miss=True)
    result.extractionFailed = result.parsedMd is None and extract_queue.has_failed(result.name, sha256)


def attach_host_file(assets: AssetStore, file: Path) -> AttachResult:
    """A mounted *file* as a live reference: a PDF with its cached markdown, anything else with its UTF-8 text."""
    result = AttachResult(name=file.name, mime=mime_for(file), path=str(file))
    if kind_of(file.name) == "pdf":
        _add_markdown(assets, result, sync_library_pdf(assets, file.name, file.read_bytes()))
    else:
        result.content = read_text_or_none(file)
    return result


def attach_project_pdf(assets: AssetStore, key: str, content: bytes) -> AttachResult:
    """The stored project PDF *key* with its cached markdown, its bytes *content* first synced into the shared library."""
    result = AttachResult(name=PurePosixPath(key).name, mime=mime_for(key), path=key)
    _add_markdown(assets, result, sync_library_pdf(assets, result.name, content))
    return result


def attach_library_pdf(assets: AssetStore, path: str) -> AttachResult:
    """A library PDF key (`PDFs/<name>`, what older chats stored) with its cached markdown. Raises StorageNotFoundError."""
    name = Path(path).name
    key = library_pdf(name)
    stored = assets.stat(key)
    if stored is None:
        raise StorageNotFoundError(key)
    result = AttachResult(name=name, mime=mime_for(path), path=key)
    _add_markdown(assets, result, stored.sha256)
    return result


def _sidecar_key(key: str) -> str:
    """Parsed-markdown sibling of an attachment: ``a/foo.pdf`` -> ``a/foo.md``, as on disk."""
    path = PurePosixPath(key)
    return str(path.with_name(f"{path.stem}.md"))


# A free name is found by listing the taken ones: uploads sent together must not find the same one
_STORE_LOCK = threading.Lock()


class ChatUploads:
    """The files uploaded into one chat. A filename that would escape the chat's prefix raises InvalidStorageKey."""

    def __init__(self, assets: AssetStore, chat_id: str, slug: str | None = None) -> None:
        self._assets = assets
        self._prefix = chat_upload_prefix(chat_id, slug)

    def _key(self, filename: str) -> str:
        return validate_key(f"{self._prefix}/{filename}")

    def _taken_names(self) -> set[str]:
        return {PurePosixPath(asset.logical_path).name for asset in self._assets.list(self._prefix)}

    def _free_name(self, filename: str) -> str:
        """*filename*, or the first free ``stem (N).suffix`` when an upload already has it."""
        taken = self._taken_names()
        if filename not in taken:
            return filename
        stem, suffix = Path(filename).stem, Path(filename).suffix
        n = 1
        while f"{stem} ({n}){suffix}" in taken:
            n += 1
        return f"{stem} ({n}){suffix}"

    def _image_name(self, filename: str) -> str:
        """``img-NN`` plus *filename*'s suffix, NN the first index no upload of the chat uses, whatever its suffix."""
        used_stems = {PurePosixPath(name).stem for name in self._taken_names()}
        index = 1
        while f"img-{index:02d}" in used_stems:
            index += 1
        return f"img-{index:02d}{Path(filename).suffix.lower()}"

    def store(self, filename: str, content: bytes, mime: str, *, overwrite: bool) -> AttachResult:
        """Store an upload under *filename*, returning text content inline.

        - An image is renamed ``img-NN`` unless *overwrite*
        - Any other file is deduplicated as ``stem (N).suffix`` unless *overwrite*

        A PDF is mirrored into the library at once: it must reach Nextcloud whether or not
        the user ever sends or parses it, and MinerU needs a real file to read.
        """
        with _STORE_LOCK:
            return self._store(filename, content, mime, overwrite=overwrite)

    def _store(self, filename: str, content: bytes, mime: str, *, overwrite: bool) -> AttachResult:
        if overwrite:
            name = filename
        elif kind_of(filename, mime) == "image":
            name = self._image_name(filename)
        else:
            name = self._free_name(filename)
        kind = kind_of(name, mime)
        replaced = self._assets.stat(self._key(name)) if kind == "pdf" else None
        # A replaced upload's text belongs to the old file, and goes first so a failed upload can be repeated.
        # Without one, `<stem>.md` is a file of the user's own.
        if replaced is not None and replaced.sha256 != hashlib.sha256(content).hexdigest():
            self._assets.delete(_sidecar_key(self._key(name)))
        self._assets.write("upload", self._key(name), content, mime=mime)
        result = AttachResult(name=name, mime=mime)
        if kind == "text":
            result.content = decode_text(content)
        elif kind == "pdf":
            replace_library_pdf(self._assets, name, content)
        return result

    async def parse(self, filenames: list[str]) -> list[AttachResult]:
        """Parse uploads to markdown, stopping the batch when MinerU is cancelled.

        The PDF library row is already written by `store`, MinerU only needs a real file in a temp dir.
        """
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
        """One upload with its markdown: a PDF's (cached or freshly extracted, stored as sidecar), a text file's content.

        Store and file work runs in a worker thread, before and after the MinerU await.
        """
        read = await asyncio.to_thread(self._read_parsed, filename, work)
        if isinstance(read, AttachResult):
            return read
        try:
            md_path, images_dir = await parse_pdf(read, work / "mineru")
        except Exception:
            log.exception("MinerU parse failed for %s", filename)
            return AttachResult(name=filename, mime=mime_for(filename))
        return await asyncio.to_thread(self._store_parsed, filename, read, md_path, images_dir)

    def _read_parsed(self, filename: str, work: Path) -> AttachResult | Path:
        """The upload's result when it needs no MinerU parse (missing, no PDF, markdown cached), else its PDF spooled into *work*."""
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
        parsed_md = None
        if is_library_pdf(self._assets, filename, content):
            parsed_md = materialize(filename, asset.sha256, self._assets, enqueue_on_miss=False)
        if parsed_md is not None:
            return self._with_sidecar(filename, parsed_md)
        pdf_path = work / Path(filename).name
        pdf_path.write_bytes(content)
        return pdf_path

    def _store_parsed(self, filename: str, pdf_path: Path, md_path: Path, images_dir: Path) -> AttachResult:
        if is_library_pdf(self._assets, filename, pdf_path.read_bytes()):
            store_library_output(self._assets, pdf_path.stem, md_path, images_dir)
        return self._with_sidecar(filename, md_path.read_text(encoding="utf-8"))

    def _with_sidecar(self, filename: str, parsed_md: str) -> AttachResult:
        """*filename* with its *parsed_md*, stored as the upload's markdown sidecar."""
        self._assets.write("upload", _sidecar_key(self._key(filename)), parsed_md.encode("utf-8"), mime="text/markdown")
        return AttachResult(name=filename, mime=mime_for(filename), parsedMd=parsed_md)

    def stored_keys(self, filename: str) -> list[str]:
        """Keys of an upload and its markdown sidecar, which deleting the upload removes. Empty when there is no such upload."""
        key = self._key(filename)
        if not any(asset.logical_path == key for asset in self._assets.list(key)):
            return []
        return [key, _sidecar_key(key)]
