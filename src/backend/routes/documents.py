"""Document routes: list, write, add, remove, move and rename the documents of projects and the notes outside of them.

A document is named by its storage key, or by its absolute path when it is a mounted file.
"""

from functools import partial
from pathlib import Path, PurePosixPath
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from backend.http_plumbing import http_errors
from backend.routes.deps import (
    ExtractionPublisher,
    get_architecture_store,
    get_asset_store,
    get_disk_files,
    get_document_store,
    get_extraction_publisher,
    get_file_roots,
    get_project_store,
    get_references,
    get_relocate,
)
from backend.routes.schemas import FileListResponse, FileMeta, StatusResponse, file_meta, folder_meta
from lib.content import document_service
from lib.content.architecture_workspace import ArchitectureStore
from lib.content.attachments import kind_of, sync_pdf
from lib.content.document_service import (
    DocumentNameConflict,
    DocumentNotFound,
    DocumentScope,
    InvalidDocumentName,
    ProjectNotFound,
    Relocate,
    under,
)
from lib.content.project_store import ProjectStore
from lib.content.references import References
from lib.foundation.text_merge import TextMergeConflict, TextMergeError
from lib.host_files.disk_files import DiskFiles
from lib.host_files.file_roots import FileRoots
from lib.host_programs import jupyter_service
from lib.storage.asset_store import AssetStore
from lib.storage.data_store import DataStore, validate_key
from lib.storage.storage_namespace import GRAPH, NOTE, architecture_prefix

router = APIRouter(prefix="/api/documents", tags=["documents"])

_DOCUMENT_NOT_FOUND = "Document not found"
_DOCUMENT_ERRORS = (
    (DocumentNotFound, 404, _DOCUMENT_NOT_FOUND),
    (DocumentNameConflict, 409, "A document with that name already exists there"),
    (ProjectNotFound, 404, None),
    (InvalidDocumentName, 400, None),
)
_CHANGED_MEANWHILE = "The document changed meanwhile and cannot be merged, so your text was not saved."


class WriteDocumentRequest(BaseModel):
    """A text document to store. With `create` it is new, so a taken name is refused instead of overwritten.

    `base` is the text a save was made from; without it the document is overwritten unchecked.
    """

    slug: str
    name: str
    content: str = ""
    create: bool = False
    base: str | None = None


class ListedDocument(FileMeta):
    """A project's document. An extraction names the path of the PDF it was made from."""

    extraction_of: str | None = None


class ProjectDocumentList(BaseModel):
    documents: list[ListedDocument]


class WrittenDocument(FileMeta):
    """The written document, with the stored text when a merge made it differ from the text the save sent."""

    content: str | None


class AddDocumentRequest(BaseModel):
    path: str


class RenameDocumentRequest(BaseModel):
    slug: str
    path: str
    name: str


class RenamedDocument(FileMeta):
    """The renamed document and the absolute paths of the other files whose content the rename rewrote."""

    changed: list[str] = Field(default_factory=list)


class RemovedDocuments(StatusResponse):
    """The keys and absolute paths a removal deleted."""

    removed: list[str]


class MoveDocumentRequest(BaseModel):
    path: str
    from_slug: str = ""
    to_slug: str = ""


class MoveToFolderRequest(BaseModel):
    path: str
    folder: str


def _valid_key(path: str) -> str:
    """*path* as a storage key, 404 when it is not a valid one."""
    with http_errors((ValueError, 404, _DOCUMENT_NOT_FOUND)):
        return validate_key(path)


def _safe_filename(name: str) -> str:
    """The final path component of a client-supplied *name*, 400 when it has none."""
    safe_name = Path(name).name
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return safe_name


def _upload_name(file: UploadFile) -> str:
    """The safe filename of an upload, 400 when it is missing or unusable."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    return _safe_filename(file.filename)


def _meta_list(files: list[tuple[str, str]]) -> list[FileMeta]:
    """The API description of each `(path, display name)` pair."""
    # Images pasted into a canvas are registered files too, and only their name tells them apart.
    return [_listed(path, name) for path, name in files if not Path(path).name.startswith("pasted-")]


def _listed(path: str, name: str) -> FileMeta:
    """The description of one listed document, a folder on disk (a LaTeX project folder) with its tree."""
    return folder_meta(path, name) if Path(path).is_absolute() and Path(path).is_dir() else file_meta(path, name=name)


def _follow_moved_reference(store: ProjectStore, roots: FileRoots, slug: str, path: str) -> str:
    """*path*, or where the missing mounted file it names was found again, which the project then references."""
    if not Path(path).is_absolute() or Path(path).exists():
        return path
    moved = roots.relocate(path)
    if moved is None:
        return path
    store.replace_file(slug, path, str(moved))
    return str(moved)


# Every handler is sync, so that blocking store and file IO never runs on the event loop.
@router.get("", response_model=ProjectDocumentList)
def list_documents(
    slug: str = Query(...),
    store: ProjectStore = Depends(get_project_store),
    architecture: ArchitectureStore = Depends(get_architecture_store),
    roots: FileRoots = Depends(get_file_roots),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> ProjectDocumentList:
    """The project's documents and its architecture sources, these named by their path in the workspace."""
    with http_errors((FileNotFoundError, 404, None)):
        files = []
        for path, name in store.list_named_files(slug):
            followed = _follow_moved_reference(store, roots, slug, path)
            # A file shown under its own name keeps doing so where it moved.
            files.append((followed, Path(followed).name if name == Path(path).name else name))
        extracted_from = document_service.extractions(store, docs, assets, slug)
    sources = [file_meta(f"{architecture_prefix(slug)}/{relative}", name=relative) for relative in architecture.source_paths()]
    # `sources` lists the workspace already, so a reference into it would show a file twice.
    listed = _meta_list([(path, name) for path, name in files if not under(path, GRAPH)]) + sources
    return ProjectDocumentList(
        documents=[ListedDocument(**meta.model_dump(), extraction_of=extracted_from.get(meta.path)) for meta in listed],
    )


@router.get("/all", response_model=FileListResponse)
def list_all_documents(store: ProjectStore = Depends(get_project_store)) -> FileListResponse:
    """Every document referenced by any project."""
    return FileListResponse(documents=_meta_list(store.list_all_named_files()))


@router.get("/notes", response_model=FileListResponse)
def list_notes(docs: DataStore = Depends(get_document_store)) -> FileListResponse:
    """Every note, a document outside of projects."""
    paths = [entry.key for entry in docs.list(NOTE) if not entry.is_dir]
    return FileListResponse(documents=_meta_list([(path, Path(path).name) for path in paths]))


@router.post("/write", response_model=WrittenDocument)
def write_document(
    req: WriteDocumentRequest,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> WrittenDocument:
    """Create or overwrite a document of a project, or a note when the slug is empty.

    - With `create` a taken name answers 409 and the existing document stays as it is
    - With a `base` the changes the document got since are merged in, 409 and nothing written when they cannot be
    """
    name = _safe_filename(req.name)
    scope = DocumentScope(req.slug)
    with http_errors(*_DOCUMENT_ERRORS, (TextMergeConflict, 409, _CHANGED_MEANWHILE), (TextMergeError, 500, None)):
        if req.create:
            key, stored = document_service.create(store, docs, scope, name, req.content.encode()), None
        else:
            key, stored = document_service.write(store, docs, assets, scope, name, req.content, req.base)
    return WrittenDocument(**file_meta(key).model_dump(), content=None if stored == req.content else stored)


@router.post("/write-binary", response_model=FileMeta)
def write_binary_document(
    file: Annotated[UploadFile, File()],
    slug: str = Query(...),
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
    publish: ExtractionPublisher = Depends(get_extraction_publisher),
) -> FileMeta:
    """Store a new binary file as a document of the project, 409 when the name is taken.

    The Markdown extracted from a PDF joins the project's documents once it is done.
    """
    with http_errors((FileNotFoundError, 404, "Project not found")):
        store.require(slug)
    name = _upload_name(file)
    content = file.file.read()
    with http_errors(*_DOCUMENT_ERRORS):
        key = document_service.create(store, docs, DocumentScope(slug), name, content)
    if kind_of(name) == "pdf":
        sync_pdf(assets, name, content, partial(publish, slug, key))
    return file_meta(key)


@router.post("/add", response_model=FileMeta)
def add_document(
    req: AddDocumentRequest,
    slug: str = Query(...),
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
) -> FileMeta:
    """Add an existing document of the library or of another project to a project."""
    key = _valid_key(req.path)
    if not (document_service.is_known(store, key) and document_service.is_stored(docs, assets, key)):
        raise HTTPException(status_code=404, detail=_DOCUMENT_NOT_FOUND)
    with http_errors((FileNotFoundError, 404, None)):
        store.add_file(slug, key)
    return file_meta(key)


@router.delete("", response_model=RemovedDocuments)
def remove_document(
    slug: str = Query(...),
    path: str = Query(...),
    store: ProjectStore = Depends(get_project_store),
    references: References = Depends(get_references),
    files: DiskFiles = Depends(get_disk_files),
) -> dict[str, str | list[str]]:
    """Remove a document from a project, and delete it with what was derived from it once nothing else references it.

    - An empty slug names a note, which is deleted outright
    - `removed` lists what was deleted. A mounted file outside the workbench folders stays on disk and out of the list
    """
    scope = DocumentScope(slug)
    with http_errors((FileNotFoundError, 404, None)):
        scope.unlink(store, path)
    removed = references.release(scope.removal(path))
    # Stored keys record their own deletion.
    files.record_removed(key for key in removed if Path(key).is_absolute())
    for key in removed:
        if Path(key).is_absolute():
            jupyter_service.host().shutdown_kernels_under(key)
    return {"status": "ok", "removed": removed}


@router.post("/move", response_model=FileMeta)
def move_document(
    req: MoveDocumentRequest,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    relocate: Relocate = Depends(get_relocate),
) -> FileMeta:
    """Move a document between projects or to and from the notes (empty slug). Whatever references it follows."""
    if req.from_slug == req.to_slug:
        raise HTTPException(status_code=400, detail="Source and destination are the same")
    key = _valid_key(req.path)
    with http_errors(*_DOCUMENT_ERRORS):
        moved = document_service.move(store, docs, relocate, key, DocumentScope(req.from_slug), DocumentScope(req.to_slug))
    return file_meta(moved)


@router.post("/move-to-folder", response_model=FileMeta)
def move_document_to_folder(
    req: MoveToFolderRequest,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
    roots: FileRoots = Depends(get_file_roots),
    relocate: Relocate = Depends(get_relocate),
) -> FileMeta:
    """Move a stored project document into a mounted folder, where it is a mounted file from then on."""
    key = _valid_key(req.path)
    with http_errors(*_DOCUMENT_ERRORS, ((NotADirectoryError, ValueError), 404, "Folder not found")):
        target = document_service.move_to_folder(store, docs, relocate, key, roots.resolve_folder(req.folder))
    if kind_of(target.name) == "pdf":
        sync_pdf(assets, target.name, target.read_bytes())
    return file_meta(str(target))


@router.post("/rename", response_model=RenamedDocument)
def rename_document(
    req: RenameDocumentRequest,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    assets: AssetStore = Depends(get_asset_store),
    roots: FileRoots = Depends(get_file_roots),
    relocate: Relocate = Depends(get_relocate),
    references: References = Depends(get_references),
    files: DiskFiles = Depends(get_disk_files),
) -> RenamedDocument:
    """Rename a stored document, or a mounted file on disk. Whatever references it follows.

    A taken name answers 409, a mounted file that may not be saved 403.
    """
    scope = DocumentScope(req.slug)
    errors = (
        *_DOCUMENT_ERRORS,
        (FileNotFoundError, 404, _DOCUMENT_NOT_FOUND),
        (PermissionError, 403, "This file cannot be renamed"),
        (ValueError, 403, None),
        (OSError, 400, None),
    )
    if Path(req.path).is_absolute():
        with http_errors(*errors):
            target, changed = document_service.rename_on_disk(store, relocate, roots, files, scope, req.path, req.name)
        jupyter_service.host().move_kernel(req.path, str(target))
        document_service.follow_library_pdf(assets, references, Path(req.path).name, target.name, target.read_bytes)
        return RenamedDocument(**file_meta(str(target), name=target.name).model_dump(), changed=[str(path) for path in changed])
    key = _valid_key(req.path)
    with http_errors(*errors):
        destination, name = document_service.rename(store, docs, relocate, scope, key, req.name)
    document_service.follow_library_pdf(assets, references, PurePosixPath(key).name, name, lambda: docs.read_bytes(destination)[0])
    return RenamedDocument(**file_meta(destination, name=name).model_dump())
