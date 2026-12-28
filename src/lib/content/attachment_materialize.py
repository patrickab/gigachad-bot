"""Shared attach/parse core for the documents/files/file_roots routes.

A PDF and its MinerU output (markdown + images) are written once per user into
the shared library namespace (``PDFs/<name>``, ``Mineru/<stem>.md``,
``Mineru/images/<stem>/...``) and mirrored to Nextcloud. The copy is read back only
to restore MinerU images an older extraction never stored. This module is the one place that writes those namespaces.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from functools import partial
import hashlib
import logging
from pathlib import Path

from config import DOCUMENTS
from lib.content import extract_queue
from lib.foundation.file_lock import file_lock
from lib.storage.asset_store import Asset, AssetStore
from lib.storage.data_store import InvalidStorageKey, StorageNotFoundError, validate_key
from lib.storage.storage_namespace import MINERU, library_images_prefix, library_markdown, library_pdf, pdf_stem

log = logging.getLogger(__name__)

# Receives the markdown of a PDF once its extraction is cached.
OnMarkdown = Callable[[str], None]


def _mirror_quietly(assets: AssetStore, asset: Asset) -> None:
    """Mirror to Nextcloud, logging failure instead of raising.

    The database row is authoritative, so a failed mirror only loses the convenience copy.
    """
    try:
        assets.mirror(asset, DOCUMENTS)
    except OSError:
        log.exception("Failed to mirror %s into Nextcloud", asset.logical_path)


def store_library_pdf(assets: AssetStore, name: str, content: bytes) -> Asset:
    """Store (or refresh) a PDF in the shared per-user library and mirror it.

    The filename is the document's identity, so re-storing a name overwrites it."""
    asset = assets.write("pdf", library_pdf(name), content, mime="application/pdf")
    _mirror_quietly(assets, asset)
    return asset


def _library_pdf_sha256(assets: AssetStore, name: str) -> str | None:
    """The stored hash of the library PDF *name*, read without its content, or None when it is not stored."""
    stored = assets.stat(library_pdf(name))
    return None if stored is None else stored.sha256


def is_library_pdf(assets: AssetStore, name: str, content: bytes) -> bool:
    """Whether the library's extraction of *name* belongs to *content*: its PDF is the same file, or was never stored."""
    return _library_pdf_sha256(assets, name) in {None, hashlib.sha256(content).hexdigest()}


def sync_library_pdf(assets: AssetStore, name: str, content: bytes) -> str:
    """`replace_library_pdf`, skipped when the library copy already equals *content*. Returns the SHA-256 of *content*."""
    sha256 = hashlib.sha256(content).hexdigest()
    with extraction_lock(name):
        if _library_pdf_sha256(assets, name) != sha256:
            _replace_locked(assets, name, content)
    return sha256


def replace_library_pdf(assets: AssetStore, name: str, content: bytes) -> None:
    """Store and mirror the PDF *name*, dropping its cached extraction when *content* changed.

    - The next `materialize` then extracts it again
    - The extraction goes first: an interruption costs a new extraction, never leaves old text beside the new PDF
    """
    with extraction_lock(name):
        _replace_locked(assets, name, content)


def extraction_lock(name: str) -> AbstractContextManager[None]:
    """The lock to hold from checking the library PDF *name* until its extraction is stored or dropped. Not reentrant."""
    return file_lock(f"pdf-extraction:{pdf_stem(name)}")


def _replace_locked(assets: AssetStore, name: str, content: bytes) -> None:
    if _library_pdf_sha256(assets, name) != hashlib.sha256(content).hexdigest():
        _drop_extraction(assets, name)
        _delete_stale_markdown_copy(name, content)
    store_library_pdf(assets, name, content)


def _drop_extraction(assets: AssetStore, name: str) -> None:
    """Delete the cached markdown and images of the library PDF *name*.

    The mirrored images stay: `restore_library_image` reads them for older chats.
    """
    stem = pdf_stem(name)
    images = assets.list(f"{library_images_prefix(stem)}/")
    for key in (library_markdown(stem), *(image.logical_path for image in images)):
        assets.delete(key)


def _delete_stale_markdown_copy(name: str, content: bytes) -> None:
    """Delete the Nextcloud copy of the markdown of *name*, unless the mirrored PDF already holds *content*.

    Instances share the Documents folder, so another one may have mirrored this PDF and its text.
    """
    pdf_copy = DOCUMENTS / library_pdf(name)
    markdown_copy = DOCUMENTS / library_markdown(pdf_stem(name))
    try:
        if pdf_copy.is_file() and pdf_copy.read_bytes() == content:
            return
        markdown_copy.unlink(missing_ok=True)
    except OSError:
        log.exception("Failed to delete the Nextcloud copy %s", markdown_copy)


def store_library_output(assets: AssetStore, stem: str, md_path: Path, images_dir: Path) -> None:
    """Persist a completed MinerU parse into this user's shared library cache."""
    md_asset = assets.write("mineru_markdown", library_markdown(stem), md_path.read_bytes(), mime="text/markdown")
    _mirror_quietly(assets, md_asset)
    if images_dir.is_dir():
        for image in sorted(images_dir.iterdir()):
            # A chat's parse batch shares one images directory, so keep only this stem's `<stem>-<n>` images.
            if image.is_file() and image.stem.rpartition("-")[0] == stem:
                key = f"{library_images_prefix(stem)}/{image.name}"
                _mirror_quietly(assets, assets.write("mineru_image", key, image.read_bytes()))


def restore_library_image(assets: AssetStore, logical_path: str) -> Asset | None:
    """Store the MinerU image *logical_path* from its Nextcloud copy, None when it is no MinerU image key or has no copy.

    - Looks at the mirror layout `Mineru/images/<stem>/<name>`, then the flat `Mineru/images/<name>` older extractions wrote
    - Lets a migrated database fill images it lacks on first open, without moving folders
    """
    try:
        parts = validate_key(logical_path).split("/")
    except InvalidStorageKey:
        return None
    if len(parts) != 4 or parts[:2] != [MINERU, "images"]:
        return None
    images = DOCUMENTS / MINERU / "images"
    for copy in (images / parts[2] / parts[3], images / parts[3]):
        if copy.is_file():
            log.info("Restoring %s from %s", logical_path, copy)
            return assets.write("mineru_image", logical_path, copy.read_bytes())
    return None


def _read_queued_pdf(assets: AssetStore, name: str, sha256: str) -> bytes | None:
    """The library PDF *name*, None when it is gone or no longer the content queued as *sha256*."""
    try:
        stored = assets.read(library_pdf(name))
    except StorageNotFoundError:
        return None
    return stored.content if stored.sha256 == sha256 else None


def _store_extraction(
    assets: AssetStore, name: str, sha256: str, on_markdown: OnMarkdown | None, stem: str, md_path: Path, images_dir: Path
) -> None:
    """Persist a background parse of the content *sha256* and hand its markdown to *on_markdown*.

    - Dropped when the library copy of the PDF *name* was replaced or deleted meanwhile
    - Written once per library: an open PDF is requested again every few seconds while its extraction runs
    """
    with extraction_lock(name):
        if _library_pdf_sha256(assets, name) != sha256:
            log.info("Discarding extraction of %s: the PDF changed meanwhile", name)
            return
        if cached_markdown(assets, name) is None:
            store_library_output(assets, stem, md_path, images_dir)
    if on_markdown is not None:
        on_markdown(md_path.read_text(encoding="utf-8"))


def cached_markdown(assets: AssetStore, name: str) -> str | None:
    """This user's cached MinerU markdown for the PDF *name*, or None when it is not extracted yet."""
    try:
        return (assets.read(library_markdown(pdf_stem(name))).content or b"").decode("utf-8")
    except StorageNotFoundError:
        return None


def materialize(
    name: str, sha256: str, assets: AssetStore, *, enqueue_on_miss: bool = True, on_markdown: OnMarkdown | None = None
) -> str | None:
    """This user's cached MinerU markdown for the PDF *name*, or None on a cache miss.

    - A miss queues background extraction unless *enqueue_on_miss* is False (for callers that parse synchronously)
      or these bytes failed recently (`extract_queue.current_failure`)
    - *on_markdown* receives the markdown once it is cached: now on a hit, after the background extraction otherwise
    - Extraction reads the library copy when its turn comes, so the caller stores it first; *sha256* is that copy's hash
    """
    markdown = cached_markdown(assets, name)
    if markdown is not None and on_markdown is not None:
        on_markdown(markdown)
    elif markdown is None and enqueue_on_miss:
        read = partial(_read_queued_pdf, assets, name, sha256)
        store = partial(_store_extraction, assets, name, sha256, on_markdown)
        extract_queue.enqueue(extract_queue.QueuedPdf(name, sha256, read, store))
    return markdown
