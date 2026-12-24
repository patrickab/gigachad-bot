"""Attaching file-root files to chats and projects as live references.

Attach copies nothing: the returned `path` is stored on the Attachment and content is
read from (and written back to) the actual file. Handlers are plain `def` because they
read files synchronously, so FastAPI runs them in its threadpool.
"""

from functools import partial
from pathlib import Path

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from backend.http_plumbing import http_errors
from backend.routes.deps import ExtractionPublisher, get_asset_store, get_extraction_publisher, get_file_roots, get_project_store
from backend.routes.schemas import FileListResponse, FileMeta, file_meta, folder_meta
from lib.asset_store import AssetStore
from lib.attachments import AttachResult, attach_host_file, attach_library_pdf, kind_of, read_text_or_none, sync_pdf
from lib.data_store import StorageNotFoundError
from lib.file_roots import FileRoots
from lib.latex import holds_root_document
from lib.project_store import ProjectStore
from lib.storage_namespace import pdf_stem

router = APIRouter(prefix="/api/fileroots", tags=["fileroots"])


class AddToProjectBody(BaseModel):
    slug: str
    paths: list[str]


@router.post("/attach", response_model=AttachResult)
def attach_file(
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    assets: AssetStore = Depends(get_asset_store),
) -> AttachResult:
    """Attach a file as a live reference: validate the path, return current content.

    - Idempotent and copy-free, the frontend re-calls it at send time to refresh content
    - A file that moved inside its mount is followed, the returned `path` is where it is now
    - PDFs are synced into the shared library (`PDFs/<name>`), which drops the cached extraction when the file changed
    - `extractionFailed` tells a PDF whose extraction failed recently from one that is still extracted
    - A library key (`PDFs/<name>`, what older chats stored) is still accepted and reads the library copy
    """
    if kind_of(path) == "pdf" and not Path(path).is_absolute():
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

    added: list[FileMeta] = []
    for folder in latex_folders:
        store.add_file(body.slug, str(folder))
        added.append(folder_meta(folder, folder.name))
    for file in files:
        if kind_of(file.name) == "pdf":
            sync_pdf(assets, file.name, file.read_bytes(), partial(publish, body.slug, pdf_stem(file.name)))
        elif read_text_or_none(file) is None:
            continue
        key = str(file)
        store.add_file(body.slug, key)
        added.append(file_meta(key))
    return FileListResponse(documents=added)


def _latex_folder(roots: FileRoots, path: str) -> Path | None:
    """*path* resolved when it is a file-root folder holding a root `.tex`, else None."""
    try:
        folder = roots.resolve_folder(path)
    except NotADirectoryError:
        return None
    return folder if holds_root_document(folder) else None
