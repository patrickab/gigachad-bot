"""Routes of the workbench for logins with host access: open and create documents, store images for them, and chat beside them."""

import asyncio
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from backend.http_plumbing import http_errors
from backend.identity import host_access_only
from backend.routes.deps import (
    Configs,
    get_asset_store,
    get_disk_files,
    get_document_store,
    get_file_roots,
    get_project_store,
    get_relocate,
    get_thread_imports,
    get_thread_owners,
    resolve_allowed,
    saved_plot,
)
import config
from lib.assistant import plot_image
from lib.content import document_service
from lib.content.attachment_materialize import sync_library_pdf
from lib.content.document_service import DocumentNameConflict, DocumentNotFound, Relocate, under
from lib.content.project_store import ProjectStore
from lib.content.references import is_project_document
from lib.content.workbench import NEW_DOCUMENT_SUFFIXES, Kind, UnsupportedPath, document_folder, new_folder, require_kind
from lib.host_files import latex, latex_templates
from lib.host_files.disk_files import DiskFiles
from lib.host_files.file_roots import FileRoots
from lib.storage.asset_store import AssetStore
from lib.storage.data_store import DataStore, InvalidStorageKey, StorageConflictError, StorageNotFoundError, validate_key
from lib.storage.storage_namespace import NOTE, PDFS, library_pdf
from lib.threads import engine
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import ThreadOwners
from lib.threads.workbench_chats import (
    ChatFileNotFound,
    ChatList,
    ChatThreadNotFound,
    DocumentChats,
    LinkedSession,
    OpenedChat,
    PathNotAllowed,
    canvas_key,
)

router = APIRouter(prefix="/api/workbench", tags=["workbench"], dependencies=[host_access_only("Workbench")])

_CONTENT: dict[Kind, str] = {"latex": latex.NEW_DOCUMENT, "markdown": ""}
_IMAGE_DIRECTORY = latex_templates.IMAGE_DIRECTORY
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
# The texts of a diagram this wide are about as large as the document's when it fills the line.
_FULL_LINE_PIXELS = 560
# A diagram of this height, in widths of the line, still fits a page with its caption.
_MAX_HEIGHT_IN_LINES = 1.2
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHAT_REFUSALS = ((UnsupportedPath, 400, None), (PathNotAllowed, 403, None), ((ChatFileNotFound, ChatThreadNotFound), 404, None))


class FilePath(BaseModel):
    """A project document key (`project/<slug>/document/<name>`) or an absolute disk path."""

    path: str


class PreparedFile(BaseModel):
    """The file to open, on disk or the key of a stored canvas."""

    path: str
    kind: Kind


class NewDocument(BaseModel):
    """A document of project `slug`, a LaTeX presentation when it names a template set in `template`."""

    slug: str
    name: str
    template: str | None = None


class Promotion(BaseModel):
    """The LaTeX file `path` of project `slug` to turn into a project folder."""

    slug: str
    path: str


class PromotedFolder(BaseModel):
    folder: str


class StoredImage(BaseModel):
    """The stored image, the text that shows it in the document, and the other files this changed.

    `placeholder_path` is relative to the LaTeX project folder, or to the folder of the Markdown file.
    """

    path: str
    placeholder_path: str
    reference: str
    changed: list[str] = []


class ThreadNotice(BaseModel):
    """The thread `thread_id` of the absolute file `path` was told where the file is now."""

    path: str
    thread_id: str


def _kind(name: str) -> Kind:
    with http_errors((UnsupportedPath, 400, None)):
        return require_kind(name)


def _prepared(path: Path | str, kind: Kind) -> PreparedFile:
    return PreparedFile(path=str(path), kind=kind)


def _pdf_on_disk(key: str, docs: DataStore, assets: AssetStore) -> Path:
    """The library's disk copy of the stored PDF *key*, written when missing or when it is a namesake's."""
    name = PurePosixPath(key).name
    mirrored = config.DOCUMENTS / PDFS / name
    is_current = mirrored.is_file()
    if is_project_document(key):
        content, _ = docs.read_bytes(key)
        sync_library_pdf(assets, name, content)
        is_current = mirrored.is_file() and mirrored.read_bytes() == content
    if is_current:
        return mirrored
    with http_errors((StorageNotFoundError, 404, "This PDF has no library copy to read")):
        return assets.mirror(assets.read(library_pdf(name)), config.DOCUMENTS)


@router.post("/prepare")
def post_prepare(
    body: FilePath,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    roots: FileRoots = Depends(get_file_roots),
    relocate: Relocate = Depends(get_relocate),
    assets: AssetStore = Depends(get_asset_store),
) -> PreparedFile:
    """The file to open for `path`. A stored Markdown or LaTeX document moves to its workbench folder on disk for good.

    - A stored PDF answers its library copy on disk, a stored canvas its key
    - A note answers 400, a workbench folder outside the file roots 403
    """
    if body.path.startswith(("/", "~/")):
        resolved = resolve_allowed(body.path, roots)
        if resolved.suffix == ".canvas":
            return _prepared(resolved, "canvas")
        kind = _kind(resolved.name)
        return _prepared(resolved, kind)
    canvas = canvas_key(body.path)
    if canvas is not None:
        if not docs.is_file(canvas):
            raise HTTPException(status_code=404, detail="Canvas not found")
        return _prepared(canvas, "canvas")
    with http_errors((InvalidStorageKey, 400, None)):
        key = validate_key(body.path)
    if under(key, NOTE):
        raise HTTPException(status_code=400, detail="Notes open in the document editor")
    with http_errors((DocumentNotFound, 404, "Document not found")):
        name = PurePosixPath(key).name if under(key, PDFS) else document_service.file_name(store, docs, key)
    kind = _kind(name)
    if kind == "pdf":
        return _prepared(_pdf_on_disk(key, docs, assets), kind)
    with http_errors((ValueError, 400, None)):
        folder = document_folder(config.WORKBENCH, kind, key.split("/")[1], Path(name).stem)
    if not roots.contains(folder / name):
        raise HTTPException(status_code=403, detail="The workbench folder is outside the allowed file roots")
    conflict = "A document with that name already exists"
    with (
        new_folder(folder),
        http_errors((DocumentNotFound, 404, "Document not found"), ((DocumentNameConflict, StorageConflictError), 409, conflict)),
    ):
        return _prepared(document_service.move_to_folder(store, docs, relocate, key, folder), kind)


@router.post("/create")
def post_create(body: NewDocument, store: ProjectStore = Depends(get_project_store)) -> FilePath:
    """Create the document `name` of project `slug` and list it in the project's files.

    - With `template` it is a LaTeX project folder, listed as such
    - A folder left over from an earlier document of that name answers 409
    """
    name = body.name.strip()
    kind = _kind(name)
    suffix = NEW_DOCUMENT_SUFFIXES.get(kind)
    if suffix is None or Path(name).suffix.lower() != suffix:
        raise HTTPException(status_code=400, detail="New documents are .md or .tex")
    template = None if body.template is None else latex_templates.template_set(body.template)
    if body.template is not None and (kind != "latex" or template is None):
        raise HTTPException(status_code=400, detail="Unknown presentation template")
    with http_errors((FileNotFoundError, 404, "Project not found"), (ValueError, 400, None)):
        store.require(body.slug)
        folder = document_folder(config.WORKBENCH, kind, body.slug, name.removesuffix(Path(name).suffix))
    conflict = "A document with that name already exists"
    if folder.exists():
        raise HTTPException(status_code=409, detail=conflict)
    with new_folder(folder):
        if template is None:
            written = listed = folder / f"{folder.name}{suffix}"
            with http_errors((FileExistsError, 409, conflict)), written.open("x", encoding="utf-8") as file:
                file.write(_CONTENT[kind])
        else:
            written, listed = folder / "main.tex", folder
            with http_errors((FileExistsError, 409, conflict)):
                template.populate(folder)
        store.add_file(body.slug, str(listed))
    return FilePath(path=str(written))


@router.post("/promote")
def post_promote(body: Promotion, store: ProjectStore = Depends(get_project_store)) -> PromotedFolder:
    """List the folder of a project's LaTeX document in place of the document. There is no way back.

    A file the project does not list answers 404, one outside its workbench folders 400, a folder listed already 409.
    """
    with http_errors((FileNotFoundError, 404, "Project not found")):
        named = dict(store.list_named_files(body.slug))
    if body.path not in named:
        raise HTTPException(status_code=404, detail="Document not found")
    source = Path(body.path)
    with http_errors((ValueError, 400, None)):
        folder = document_folder(config.WORKBENCH, "latex", body.slug, source.parent.name)
    if source.suffix.lower() != ".tex" or source != folder / source.name:
        raise HTTPException(status_code=400, detail="Only a LaTeX document in a workbench folder becomes a project")
    if str(folder) in named:
        raise HTTPException(status_code=409, detail="This folder is already listed")
    shown = named[body.path]
    store.replace_file(body.slug, body.path, str(folder), name=Path(shown).stem if shown.lower().endswith(".tex") else shown)
    return PromotedFolder(folder=str(folder))


@router.post("/image")
def post_image(
    file: Annotated[UploadFile, File()],
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    files: DiskFiles = Depends(get_disk_files),
) -> StoredImage:
    """Store the PNG `file` pasted into the workbench file `path` and say how to reference it.

    - It goes into `imgs/` of the LaTeX project folder, or beside the Markdown file
    - A LaTeX root file that does not load `graphicx` gets it
    - Anything but a PNG answers 400, more than 20 MB 413, a name already taken 409
    """
    source = resolve_allowed(path, roots)
    kind = _kind(source.name)
    if kind == "pdf":
        raise HTTPException(status_code=400, detail="Images are pasted into .tex and .md files")
    content = file.file.read(_MAX_IMAGE_BYTES + 1)
    if len(content) > _MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Images are at most 20 MB")
    if not content.startswith(_PNG_SIGNATURE):
        raise HTTPException(status_code=400, detail="Only PNG images can be pasted")
    return _stored_image(source, content, f"img-{datetime.now():%Y%m%d-%H%M%S}.png", roots, files)


class PlotInsertion(BaseModel):
    """The saved plot `plot` (a document key or a file on disk) to insert into the workbench file `path`."""

    path: str
    plot: str


@router.post("/plot")
async def post_plot(
    body: PlotInsertion,
    roots: FileRoots = Depends(get_file_roots),
    files: DiskFiles = Depends(get_disk_files),
    docs: DataStore = Depends(get_document_store),
) -> StoredImage:
    """Store a saved plot like a pasted image, a PDF for LaTeX and a PNG for Markdown, and say how to reference it.

    - The image does not follow later changes of the plot
    - A figure that cannot be drawn answers 422
    """
    source = resolve_allowed(body.path, roots)
    kind = _kind(source.name)
    if kind not in ("latex", "markdown"):
        raise HTTPException(status_code=400, detail="Plots are inserted into .tex and .md files")
    name, figure = await asyncio.to_thread(saved_plot, body.plot, docs, roots)
    image_format = "pdf" if kind == "latex" else "png"
    with http_errors((plot_image.PlotImageFailed, 422, None)):
        content = await plot_image.render(figure, image_format)
    file_name = f"{plot_image.file_stem(name)}-{datetime.now():%Y%m%d-%H%M%S}.{image_format}"
    return await asyncio.to_thread(_stored_image, source, content, file_name, roots, files)


class DiagramInsertion(BaseModel):
    """The drawing of the diagram `name`, its size in CSS pixels, to insert into the LaTeX file `path`."""

    path: str
    name: str
    svg: str = Field(max_length=_MAX_IMAGE_BYTES)
    width: float = Field(gt=0, le=plot_image.MAX_PRINT_PIXELS)
    height: float = Field(gt=0, le=plot_image.MAX_PRINT_PIXELS)


@router.post("/diagram")
async def post_diagram(
    body: DiagramInsertion, roots: FileRoots = Depends(get_file_roots), files: DiskFiles = Depends(get_disk_files)
) -> StoredImage:
    """Store a diagram the app has drawn as a PDF, like a pasted image, and say how to reference it.

    A small diagram stays small and a tall one fits the page.
    """
    source = resolve_allowed(body.path, roots)
    if _kind(source.name) != "latex":
        raise HTTPException(status_code=400, detail="Diagrams are stored as images for .tex files only")
    with http_errors((plot_image.PlotImageFailed, 422, None)):
        content = await plot_image.print_diagram(body.svg, body.width, body.height)
    file_name = f"{plot_image.file_stem(body.name)}-{datetime.now():%Y%m%d-%H%M%S}.pdf"
    share = min(1, body.width / _FULL_LINE_PIXELS, _MAX_HEIGHT_IN_LINES * body.width / body.height)
    return await asyncio.to_thread(_stored_image, source, content, file_name, roots, files, share)


def _stored_image(
    source: Path, content: bytes, name: str, roots: FileRoots, files: DiskFiles, line_share: float = 1
) -> StoredImage:
    """Store *content* as `imgs/<name>` for the workbench file *source*.

    *line_share*: the part of the line's width it takes in a LaTeX document that is no presentation.
    """
    kind = _kind(source.name)
    project = None if kind == "markdown" else latex.project_of(source, ceiling=roots.ceiling_of(source))
    base = source.parent if project is None else project.folder
    theme = None if project is None or project.root is None else latex_templates.presentation_theme(project.root)
    target = base / _IMAGE_DIRECTORY / name
    with http_errors((FileExistsError, 409, "An image with that name exists already"), (OSError, 400, None)):
        target.parent.mkdir(parents=True, exist_ok=True)
        target = files.create(target, content)
    changed = []
    if project is not None and project.root is not None and theme is None and latex.ensure_package(project.root, "graphicx"):
        files.record(project.root)
        changed.append(str(project.root))
    image = f"{_IMAGE_DIRECTORY}/{name}"
    reference = _image_reference(kind, theme, image, line_share)
    return StoredImage(path=str(target), placeholder_path=image, reference=reference, changed=changed)


def _image_reference(kind: Kind, theme: latex_templates.TemplateSet | None, image: str, line_share: float) -> str:
    if kind == "markdown":
        return f"![]({image})"
    themed = None if theme is None else theme.image_reference(image)
    share = "" if line_share == 1 else f"{line_share:.2f}"
    return themed or rf"\includegraphics[width={share}\linewidth]{{{image}}}"


class ChatTarget(BaseModel):
    """The chat to open beside `path`, an absolute file, a LaTeX project folder or the key of a stored canvas.

    - `thread_id` resumes that thread, `new` starts one, otherwise the active thread resumes
    - `model` applies to a new thread only
    """

    path: str
    thread_id: str | None = None
    new: bool = False
    model: engine.ModelRef | None = None


def get_document_chats(
    docs: Annotated[DataStore, Depends(get_document_store)],
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    assets: Annotated[AssetStore, Depends(get_asset_store)],
    owners: Annotated[ThreadOwners, Depends(get_thread_owners)],
    imports: Annotated[ThreadImports, Depends(get_thread_imports)],
    configs: Configs,
) -> DocumentChats:
    return DocumentChats(docs, roots, assets, owners, imports, configs)


Chats = Annotated[DocumentChats, Depends(get_document_chats)]


@router.post("/chat")
async def post_chat(body: ChatTarget, chats: Chats) -> OpenedChat:
    """Open the chat of a file and make its thread the file's active one.

    - A lost active thread is replaced by a new one, a lost `thread_id` answers 404
    - 503 while the engine is down, no link changes then
    """
    with http_errors(*_CHAT_REFUSALS):
        return await chats.open(body.path, thread_id=body.thread_id, new=body.new, model=body.model)


@router.get("/chats")
async def get_chats(path: str, chats: Chats) -> ChatList:
    """The chats of `path`, an absolute file, a LaTeX project folder or the key of a stored canvas."""
    with http_errors(*_CHAT_REFUSALS):
        return await chats.of(path)


@router.post("/chat/informed")
def post_chat_informed(body: ThreadNotice, chats: Chats) -> LinkedSession:
    """Record that the thread knows where the file is now, so that its messages stop naming the path."""
    with http_errors(*_CHAT_REFUSALS):
        return chats.inform(body.path, body.thread_id)
