"""Attaching file-root files to chats and projects, and stored project PDFs to chats, as live references.

Attach copies nothing: the returned `path` is stored on the Attachment and content is
read from (and written back to) the actual file. A PDF's text is the one exception:
it comes from the shared library, which holds one PDF per name and is synced to the attached one first.
Handlers are plain `def` because they read files synchronously, so FastAPI runs them in its threadpool.
"""

from functools import partial
from pathlib import Path

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from backend.http_plumbing import http_errors
from backend.routes.deps import (
    ExtractionPublisher,
    get_asset_store,
    get_document_store,
    get_extraction_publisher,
    get_file_roots,
    get_project_store,
)
from backend.routes.schemas import FileListResponse, FileMeta, file_meta, folder_meta
from lib.content.attachments import (
    AttachResult,
    attach_host_file,
    attach_library_pdf,
    attach_project_pdf,
    kind_of,
    read_text_or_none,
    sync_pdf,
)
from lib.content.project_store import ProjectStore
from lib.content.references import is_project_document
from lib.host_files.file_roots import FileRoots
from lib.host_files.latex import holds_root_document
from lib.storage.asset_store import AssetStore
from lib.storage.data_store import DataStore, InvalidStorageKey, StorageNotFoundError

router = APIRouter(prefix="/api/fileroots", tags=["fileroots"])


class AddToProjectBody(BaseModel):
    slug: str
    paths: list[str]


@router.post("/attach", response_model=AttachResult)
def attach_file(
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> AttachResult:
    """Attach a file as a live reference: validate the path, return current content.

    - Idempotent and copy-free, the frontend re-calls it at send time to refresh content
    - A file that moved inside its mount is followed, the returned `path` is where it is now
    - PDFs are synced into the shared library (`PDFs/<name>`), which drops the cached extraction when the file changed
    - `extractionFailed` tells a PDF whose extraction failed recently from one that is still extracted
    - A stored project PDF (`project/<slug>/document/<name>`) is synced the same way and keeps its key as `path`
    - A library key (`PDFs/<name>`, what older chats stored) is still accepted and reads the library copy
    """
    is_stored_pdf = kind_of(path) == "pdf" and not Path(path).is_absolute()
    if is_stored_pdf and is_project_document(path):
        with http_errors(((StorageNotFoundError, InvalidStorageKey), 404, None)):
            content, _ = docs.read_bytes(path)
        return attach_project_pdf(assets, path, content)
    if is_stored_pdf:
        with http_errors((StorageNotFoundError, 404, None)):
            return attach_library_pdf(assets, path)

    with http_errors(((FileNotFoundError, ValueError), 404, None)):
        resolved = roots.resolve_reference(path)
    return attach_host_file(assets, resolved)


@router.post("/add-to-project", response_model=FileListResponse)
def add_to_project(
    body: AddToProjectBody,
    roots: FileRoots = Depends(get_file_roots),
    store: ProjectStore = Depends(get_project_store),
    assets: AssetStore = Depends(get_asset_store),
    publish: ExtractionPublisher = Depends(get_extraction_publisher),
) -> FileListResponse:
    """Reference file-root files and LaTeX project folders from a project.

    - A folder holding a root `.tex` stays one folder entry, any other folder expands to its files recursively
    - Every entry is stored as its absolute path, so the project always sees the mounted file or folder
      and removing it from the project never touches the filesystem
    - PDFs are also synced into the shared library and queued for extraction, as on attach,
      and their Markdown joins the project's files once done
    - Files that are neither PDF nor valid UTF-8 text are skipped
    """
    with http_errors((FileNotFoundError, 404, None), (ValueError, 400, None)):
        store.require(body.slug)
        latex_folders = [folder for path in body.paths if (folder := _latex_folder(roots, path)) is not None]
        files = roots.files_under([path for path in body.paths if Path(path).expanduser().resolve() not in latex_folders])

    files = [file for file in files if kind_of(file.name) == "pdf" or read_text_or_none(file) is not None]
    store.add_files(body.slug, [str(path) for path in [*latex_folders, *files]])
    # After listing: a cached Markdown is published at once, and marked only for a listed PDF
    for file in files:
        if kind_of(file.name) == "pdf":
            sync_pdf(assets, file.name, file.read_bytes(), partial(publish, body.slug, str(file)))

    added: list[FileMeta] = [folder_meta(folder, folder.name) for folder in latex_folders]
    added += [file_meta(str(file)) for file in files]
    return FileListResponse(documents=added)


def _latex_folder(roots: FileRoots, path: str) -> Path | None:
    """*path* resolved when it is a file-root folder holding a root `.tex`, else None."""
    try:
        folder = roots.resolve_folder(path)
    except NotADirectoryError:
        return None
    return folder if holds_root_document(folder) else None
