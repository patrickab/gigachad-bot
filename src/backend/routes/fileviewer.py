"""Routes that show one file by its path: its text, its bytes, or the canvas with a PDF's annotations.

A path the app stores is read from storage, any other path from the host's disk when the file roots allow it.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.http_plumbing import REVALIDATE, content_policy, http_errors, not_modified
from backend.routes.deps import get_asset_store, get_document_store, get_file_roots, resolve_allowed
from backend.routes.schemas import FileContent
from lib.content import document_library as lib_docs
from lib.content.architecture_workspace import ArchitectureError, ArchitectureStore, split_source_path
from lib.content.references import annotation_canvas
from lib.foundation.mime import mime_for
from lib.host_files.file_roots import FileRoots
from lib.storage.asset_store import Asset, AssetStore
from lib.storage.data_store import DataStore, Entry, StorageNotFoundError, read_text

router = APIRouter(prefix="/api/fileviewer", tags=["fileviewer"])

_SINGLE_RANGE = re.compile(r"bytes=(\d*)-(\d*)")


class AnnotationCanvas(BaseModel):
    key: str


def _stored(path: str, docs: DataStore) -> str | None:
    """The storage key of *path*, None when storage does not hold it."""
    key = lib_docs.storage_key(path)
    return key if key is not None and docs.exists(key) else None


@router.get("/text", response_model=FileContent)
def read_text_content(
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
) -> FileContent:
    if architecture := split_source_path(path):
        slug, relative = architecture
        with http_errors(((StorageNotFoundError, ArchitectureError), 404, "File not found")):
            return FileContent(path=path, content=ArchitectureStore.for_project(docs, slug, roots.roots()).read_source(relative))
    key = _stored(path, docs)
    if key is not None:
        with http_errors((StorageNotFoundError, 404, "File not found")):
            content, _ = read_text(docs, key)
        return FileContent(path=path, content=content)

    resolved = resolve_allowed(path, roots)
    # A lossy decode would let the editor save replacement characters over a binary file
    with http_errors(
        (UnicodeDecodeError, 415, "Not a UTF-8 text file"),
        (PermissionError, 403, "Unknown file path"),
        (OSError, 500, None),
    ):
        content = resolved.read_text(encoding="utf-8")
    return FileContent(path=path, content=content)


def _byte_range(request: Request, etag: str, size: int) -> tuple[int, int] | None:
    """The start and exclusive end the request asks for, None for the whole file. 416 when it starts past the end."""
    # HTTP allows the whole file as the answer to several, malformed or stale (`If-Range`) ranges
    header = request.headers.get("range")
    if header is None or request.headers.get("if-range", etag) != etag:
        return None
    match = _SINGLE_RANGE.fullmatch(header.strip())
    if match is None or match.groups() == ("", ""):
        return None
    first, last = match.groups()
    if first:
        start, end = int(first), min(size, int(last) + 1) if last else size
    else:
        start, end = max(0, size - int(last)), size
    if start >= size:
        raise HTTPException(status_code=416, detail="Range not satisfiable", headers={"Content-Range": f"bytes */{size}"})
    return (start, end) if start < end else None


@dataclass(frozen=True)
class _StoredFile:
    """A file in storage, answered without reading all of its bytes for a range or a revalidation."""

    etag: str
    size: int
    media_type: str

    def read(self) -> tuple[bytes, str | None]:
        """The content and its ETag, which is None when the file changed since its metadata was read."""
        raise NotImplementedError

    def read_range(self, start: int, length: int) -> bytes:
        raise NotImplementedError

    def sha256(self) -> str:
        raise NotImplementedError

    def response(self, request: Request) -> Response:
        """The content, a range of it or a 304. StorageNotFoundError when the file was deleted meanwhile."""
        # Also on a 304: stored HTML must not run scripts on the API's origin
        policy = content_policy(self.media_type)
        if (unchanged := not_modified(request, self.etag)) is not None:
            unchanged.headers.update(policy)
            return unchanged
        headers = {"Content-Disposition": "inline", "Accept-Ranges": "bytes", "Cache-Control": REVALIDATE, **policy}
        span = _byte_range(request, self.etag, self.size)
        if span is None:
            content, etag = self.read()
            if etag is not None:
                headers["ETag"] = etag
            return Response(content=content, media_type=self.media_type, headers=headers)
        start, end = span
        content = self.read_range(start, end - start)
        headers |= {"ETag": self.etag, "Content-Range": f"bytes {start}-{start + len(content) - 1}/{self.size}"}
        return Response(content=content, status_code=206, media_type=self.media_type, headers=headers)


@dataclass(frozen=True)
class _StoredDocument(_StoredFile):
    docs: DataStore
    key: str
    entry: Entry

    @classmethod
    def of(cls, docs: DataStore, key: str, entry: Entry) -> "_StoredDocument":
        # Version and last write together: a deleted and re-created key restarts at version 1
        etag = f'"{entry.revision.token}-{int(entry.modified.timestamp() * 1_000_000)}"'
        return cls(etag, entry.size, mime_for(key), docs, key, entry)

    def read(self) -> tuple[bytes, str | None]:
        content, revision = self.docs.read_bytes(self.key)
        return content, self.etag if revision == self.entry.revision else None

    def read_range(self, start: int, length: int) -> bytes:
        return self.docs.read_range(self.key, start, length)

    def sha256(self) -> str:
        with http_errors((StorageNotFoundError, 404, "File not found")):
            return self.docs.sha256(self.key)


@dataclass(frozen=True)
class StoredAsset(_StoredFile):
    assets: AssetStore
    asset: Asset

    @classmethod
    def of(cls, assets: AssetStore, asset: Asset, media_type: str) -> "StoredAsset":
        return cls(f'"{asset.sha256}"', asset.size_bytes, media_type, assets, asset)

    def read(self) -> tuple[bytes, str | None]:
        asset = self.assets.read(self.asset.logical_path)
        return asset.content or b"", f'"{asset.sha256}"'

    def read_range(self, start: int, length: int) -> bytes:
        return self.assets.read_range(self.asset.logical_path, start, length)

    def sha256(self) -> str:
        return self.asset.sha256


@dataclass(frozen=True)
class _HostFile:
    path: Path

    def response(self, request: Request) -> Response:
        with http_errors((OSError, 404, "File not found")):
            stat = self.path.stat()
        media_type = mime_for(self.path)
        # FileResponse serves ranges and sets an ETag, but never answers a matching one with 304
        file_response = FileResponse(
            self.path,
            media_type=media_type,
            content_disposition_type="inline",
            stat_result=stat,
            headers={"Cache-Control": REVALIDATE},
        )
        response = not_modified(request, file_response.headers["etag"]) or file_response
        response.headers.update(content_policy(media_type))
        return response

    def sha256(self) -> str:
        with http_errors((OSError, 404, "File not found")), self.path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()


def _raw_source(path: str, roots: FileRoots, docs: DataStore, assets: AssetStore) -> _StoredFile | _HostFile:
    """The stored document or asset at *path*, else the file on the host's disk when the file roots allow it."""
    key = lib_docs.storage_key(path)
    if key is not None:
        entry = docs.stat(key)
        if entry is not None:
            if entry.is_dir:
                raise HTTPException(status_code=404, detail="File not found")
            return _StoredDocument.of(docs, key, entry)
        asset = assets.stat(key)
        if asset is not None:
            return StoredAsset.of(assets, asset, mime_for(path))
    return _HostFile(resolve_allowed(path, roots))


@router.get("/raw")
def read_raw(
    request: Request,
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> Response:
    with http_errors((StorageNotFoundError, 404, "File not found")):
        return _raw_source(path, roots, docs, assets).response(request)


@router.post("/annotations", response_model=AnnotationCanvas)
def open_pdf_annotations(
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> dict[str, str]:
    """The key of the canvas with the annotations of the PDF at *path*, created empty on first use.

    PDFs with the same content share one canvas, and a PDF whose content changes gets a new one.
    """
    source = _raw_source(path, roots, docs, assets)
    host = str(source.path) if isinstance(source, _HostFile) else None
    return {"key": annotation_canvas(docs, source.sha256(), host)}
