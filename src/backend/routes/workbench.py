"""Workbench files on disk (`lib.workbench`) and the chat sessions of each, for logins with host access.

- `/chat*`: the agent threads of a file (`workbench/chats.json`, G4), threads of role `workbench-<kind>` (the role
  carries the kind's prompt) opened through `lib.engine` (contract workbench-chat). A PDF chat gets the path of the
  PDF's extracted text (G3), a LaTeX chat the folder of the template sets
- Ownership: a new thread is registered to the user (`lib.thread_owners`) and gets its config record
  (`lib.thread_configs`: its role, a chosen model as deviations) before it is linked or answered; a linked id the user
  does not own is treated like a thread the engine lost
- Pi session ids linked before chats were threads are carried over: each becomes the user's continuable thread recorded
  as imported from its session file (`lib.thread_imports`, the file found through `lib.pi_session_files`); nothing is
  imported, an id without such a record stays linked by its session id
- Engine failures escape to the app's `UPSTREAM_ERRORS` (503 down); no link changes before the engine answered
"""

import asyncio
from contextlib import suppress
from datetime import datetime
import hashlib
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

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
)
import config
from lib import document_service, engine, extract_queue, latex, latex_templates, pi_session_files
from lib.asset_store import AssetStore
from lib.async_utils import KeyedLocks
from lib.attachment_materialize import sync_library_pdf
from lib.attachments import sync_pdf
from lib.data_store import DataStore, InvalidStorageKey, StorageConflictError, StorageNotFoundError, validate_key
from lib.disk_files import DiskFiles
from lib.document_service import DocumentNameConflict, DocumentNotFound, Relocate, under
from lib.file_roots import FileRoots
from lib.project_store import ProjectStore
from lib.references import is_project_document
from lib.storage_namespace import MINERU, NOTE, PDFS, library_markdown, library_pdf, pdf_stem
from lib.thread_configs import Deviations, ThreadConfig
from lib.thread_imports import ThreadImports
from lib.thread_owners import ThreadNotOwned, ThreadOwners
from lib.workbench import Kind, document_folder, kind_directory, kind_of, new_folder, suffix_of
from lib.workbench.links import Link, SessionLinks
from lib.workbench.prompts import ChatKind

router = APIRouter(prefix="/api/workbench", tags=["workbench"], dependencies=[host_access_only("Workbench")])

_CONTENT: dict[Kind, str] = {"latex": latex.NEW_DOCUMENT, "markdown": ""}
_IMAGE_DIRECTORY = latex_templates.IMAGE_DIRECTORY
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# The chat of each file key being opened in this process, so concurrent first opens share the thread the first one starts.
_opening: KeyedLocks[str] = KeyedLocks()
_ENGINE_CONFLICT = "conflict"  # harness-bridge's `ErrorCode` for a thread that is in use


class FilePath(BaseModel):
    """A project document key (`project/<slug>/document/<name>`) or an absolute disk path."""

    path: str


class PreparedFile(BaseModel):
    """The file on disk and its kind."""

    path: str
    kind: Kind


class NewDocument(BaseModel):
    """The document `name` of project `slug`, a LaTeX presentation of the template set `template` when given."""

    slug: str
    name: str
    template: str | None = None


class Promotion(BaseModel):
    """The LaTeX file `path` of project `slug` becomes a project folder."""

    slug: str
    path: str


class PromotedFolder(BaseModel):
    folder: str


class StoredImage(BaseModel):
    """Where a pasted image went, its path relative to the folder it is stored under (the project folder for LaTeX)
    and the text that references it from the file it was pasted into."""

    path: str
    placeholder_path: str
    reference: str
    changed: list[str] = []


class LinkedSession(BaseModel):
    """The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path."""

    session_id: str | None
    session_ids: list[str]
    moved: list[str] = []


class ThreadNotice(BaseModel):
    """The thread `thread_id` of the absolute file `path` was told where the file is now."""

    path: str
    thread_id: str


def _linked_session(link: Link) -> LinkedSession:
    return LinkedSession(session_id=link.active, session_ids=list(link.sessions), moved=list(link.moved))


def _link_key(path: str) -> str:
    """*path*, 400 unless it is absolute or a stored canvas key (`_canvas_key`)."""
    if not PurePosixPath(path).is_absolute() and _canvas_key(path) is None:
        raise HTTPException(status_code=400, detail="Path must be absolute or a canvas key")
    return path


def _canvas_key(path: str) -> str | None:
    """*path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves rewrite."""
    try:
        key = validate_key(path)
    except InvalidStorageKey:
        return None
    return key if PurePosixPath(key).suffix == ".canvas" else None


def _kind(name: str) -> Kind:
    kind = kind_of(name)
    if kind is None:
        raise HTTPException(status_code=400, detail="The workbench edits only .tex, .bib, .sty, .cls and .md files")
    return kind


def _prepared(path: Path | str, kind: Kind) -> PreparedFile:
    return PreparedFile(path=str(path), kind=kind)


def _pdf_on_disk(key: str, docs: DataStore, assets: AssetStore) -> Path:
    """The disk copy of the stored PDF `key`: its library mirror, written again when missing.

    The library holds one PDF per name, so a project document's bytes replace those of a namesake first.
    """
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
    """The disk file to open for `path`: an absolute file resolved in place, a stored project document moved into its workbench folder.

    - A stored PDF is never moved, its library copy on disk is read where it is, for a project PDF with that document's bytes
    - A stored canvas stays stored and answers its key, its sessions see it through screenshots
    - Notes stay stored and open in the document editor, so their keys answer 400
    - A workbench folder the file roots cannot reach answers 403 and nothing moves
    """
    if PurePosixPath(body.path).is_absolute():
        resolved = resolve_allowed(body.path, roots)
        if resolved.suffix == ".canvas":
            return _prepared(resolved, "canvas")
        kind = _kind(resolved.name)
        return _prepared(resolved, kind)
    canvas = _canvas_key(body.path)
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
    """Create the document `name` of project `slug` in its workbench folder and list it in the project's files.

    - With `template` the document is a LaTeX project folder, listed as such: `main.tex` from the set's skeleton,
      its theme `.sty` and `imgs/`
    - A template for a Markdown document or one that is no template set answers 400
    - A folder that exists already answers 409 even without a file of that name, a leftover is never adopted
    - A failure to list it removes the new folder with everything written into it
    """
    name = body.name.strip()
    kind = _kind(name)
    if kind == "pdf" or Path(name).suffix.lower() != suffix_of(kind):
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
            written = listed = folder / f"{folder.name}{suffix_of(kind)}"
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
    """Replace the listed `.tex` directly inside `<slug>/<folder>/` of a project by that folder, where it was in the list.
    There is no way back.

    - A file the project does not list answers 404, any other path 400, a folder that is listed already 409
    - A display name `X.tex` becomes `X`, other display names stay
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
    """Store the PNG `file` pasted into the workbench file `path` as `imgs/img-<YYYYMMDD-HHMMSS>.png` and say how to reference it.

    - A LaTeX file stores into its project folder and is referenced by `\\includegraphics`, a Markdown file next to itself with `![]()`
    - A LaTeX presentation of a template set is referenced by the set's image macro
    - A LaTeX root that does not load `graphicx` gets it, so the reference builds. Beamer, so every presentation, loads it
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
    project = None if kind == "markdown" else latex.project_of(source, ceiling=roots.ceiling_of(source))
    base = source.parent if project is None else project.folder
    theme = None if project is None or project.root is None else latex_templates.presentation_theme(project.root)
    name = f"img-{datetime.now():%Y%m%d-%H%M%S}.png"
    target = base / _IMAGE_DIRECTORY / name
    with http_errors((FileExistsError, 409, "An image with that name exists already"), (OSError, 400, None)):
        target.parent.mkdir(parents=True, exist_ok=True)
        target = files.create(target, content)
    changed = []
    if project is not None and project.root is not None and theme is None and latex.ensure_package(project.root, "graphicx"):
        files.record(project.root)
        changed.append(str(project.root))
    image = f"{_IMAGE_DIRECTORY}/{name}"
    return StoredImage(path=str(target), placeholder_path=image, reference=_image_reference(kind, theme, image), changed=changed)


def _image_reference(kind: Kind, theme: latex_templates.TemplateSet | None, image: str) -> str:
    """The text that shows *image* in a *kind* document: Markdown `![]()`, the presentation *theme*'s image macro,
    else `\\includegraphics`."""
    if kind == "markdown":
        return f"![]({image})"
    themed = None if theme is None else theme.image_reference(image)
    return themed or rf"\includegraphics[width=\linewidth]{{{image}}}"


class ChatTarget(BaseModel):
    """Open the chat of `path` (an absolute file, LaTeX project folder or notebook, or a stored canvas key).

    `thread_id` resumes that thread, `new` starts one, otherwise the active thread resumes (a new one without).
    `model` applies to a new thread only (None: the role's defaults), a resumed one keeps its own
    """

    path: str
    thread_id: str | None = None
    new: bool = False
    model: engine.ModelRef | None = None


class PdfText(BaseModel):
    """The PDF's extracted text: `ready` at the absolute `path`, `pending` while the extraction runs, or `failed`
    when it failed recently."""

    state: Literal["ready", "pending", "failed"]
    path: str | None = None


class OpenedChat(BaseModel):
    """The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the
    absolute folder of the template sets."""

    thread: engine.ThreadSummary
    link: LinkedSession
    kind: ChatKind
    cwd: str
    pdf_text: PdfText | None = None
    templates: str | None = None


class ChatList(BaseModel):
    """The file's link and its linked threads the user owns and the engine still has, unarchived, in link order."""

    link: LinkedSession
    threads: list[engine.ThreadSummary]


class Chat(BaseModel):
    """Where a chat runs: the file (or canvas key) it is about, its kind and its folder."""

    file: str
    kind: ChatKind
    cwd: Path


def _chat(path: str, docs: DataStore, roots: FileRoots) -> Chat:
    """The chat of *path*, validated: 400 for a relative path or a file the workbench does not chat about, 403 outside
    the file roots, 404 when missing.

    - A canvas (stored or on disk), Markdown and PDF chat in their kind's directory, created when missing
    - A LaTeX file chats in its project folder, a LaTeX project folder in itself (it holds a `.tex`)
    - A notebook chats where its kernel runs: the mounted root holding it, else its folder
    """
    canvas = _canvas_key(path)
    if not PurePosixPath(path).is_absolute():
        if canvas is None:
            raise HTTPException(status_code=400, detail="Path must be absolute or a canvas key")
        if not docs.is_file(canvas):
            raise HTTPException(status_code=404, detail="Canvas not found")
        return Chat(file=canvas, kind="canvas", cwd=kind_directory(config.WORKBENCH, "canvas"))
    if Path(path).is_dir():
        with http_errors((ValueError, 403, "Unknown folder")):
            folder = roots.resolve_folder(path)
        if not any(folder.glob("*.tex")):
            raise HTTPException(status_code=400, detail="The folder is no LaTeX project")
        return Chat(file=str(folder), kind="latex", cwd=folder)
    file = resolve_allowed(path, roots)
    if file.suffix == ".canvas":
        return Chat(file=str(file), kind="canvas", cwd=kind_directory(config.WORKBENCH, "canvas"))
    if file.suffix.lower() == ".ipynb":
        with suppress(ValueError):
            return Chat(file=str(file), kind="notebook", cwd=roots.root_of(str(file)))
        return Chat(file=str(file), kind="notebook", cwd=file.parent)
    kind = _kind(file.name)
    if kind == "latex":
        return Chat(file=str(file), kind=kind, cwd=latex.project_of(file, ceiling=roots.ceiling_of(file)).folder)
    return Chat(file=str(file), kind=kind, cwd=kind_directory(config.WORKBENCH, kind))


def _pdf_text(pdf: Path, assets: AssetStore) -> PdfText:
    """The PDF's MinerU markdown on disk (`<Documents>/Mineru/<stem>.md`), written when missing or stale. Pending
    while it is extracted, queued here when needed, and failed when that extraction failed recently."""
    content = pdf.read_bytes()
    markdown = sync_pdf(assets, pdf.name, content)
    if markdown is None:
        has_failed = extract_queue.has_failed(pdf.name, hashlib.sha256(content).hexdigest())
        return PdfText(state="failed" if has_failed else "pending")
    stem = pdf_stem(pdf.name)
    text = config.DOCUMENTS / MINERU / f"{stem}.md"
    if not text.is_file() or text.read_text(encoding="utf-8") != markdown:
        text = assets.mirror(assets.read(library_markdown(stem)), config.DOCUMENTS)
    return PdfText(state="ready", path=str(text))


def _prepare_chat(path: str, docs: DataStore, roots: FileRoots, assets: AssetStore) -> tuple[Chat, PdfText | None]:
    """The chat of *path* with its folder made and, for a PDF, its text."""
    chat = _chat(path, docs, roots)
    if chat.cwd.parent == config.WORKBENCH:
        chat.cwd.mkdir(parents=True, exist_ok=True)
    pdf_text = _pdf_text(Path(chat.file), assets) if chat.kind == "pdf" else None
    return chat, pdf_text


async def _carried_over(key: str, link: Link, links: SessionLinks, owners: ThreadOwners, imports: ThreadImports) -> Link:
    """*link* with every Pi session id stored before chats were threads replaced by the thread recorded as imported
    from that session's file, stored so. An id that is no Pi session file, or has no such thread of the user's, stays."""
    owned = set(await asyncio.to_thread(owners.owned))
    unowned = [linked_id for linked_id in link.sessions if linked_id not in owned]
    if not unowned:
        return link
    renamed: dict[str, str] = {}
    session_roots = pi_session_files.interactive_session_roots()
    for session_id in unowned:
        session_file = await asyncio.to_thread(pi_session_files.find_session_file, session_id, session_roots)
        if session_file is None:
            continue
        imported = await asyncio.to_thread(imports.by_path, session_file)
        is_users_continuable_import = imported is not None and imported.continuable and imported.thread_id in owned
        if is_users_continuable_import:
            renamed[session_id] = imported.thread_id
    if not renamed:
        return link
    return await asyncio.to_thread(links.rename, key, renamed)


async def _resumable(thread_id: str, owners: ThreadOwners) -> engine.ThreadSummary | None:
    """The thread *thread_id* when the user owns it and the engine still has it, else None. Engine down raises."""
    try:
        await asyncio.to_thread(owners.require, thread_id)
        return await engine.get_thread(thread_id)
    except (ThreadNotOwned, engine.ThreadNotFound):
        return None


async def _in_existing_folder(thread: engine.ThreadSummary, folder: Path) -> engine.ThreadSummary:
    """*thread*, moved to *folder* when its own is gone: a project rename moves a LaTeX document's folder.

    A thread in use cannot be moved and stays as it is; the next open tries again.
    """
    if await asyncio.to_thread(Path(thread.cwd).is_dir):
        return thread
    try:
        return await engine.move_thread(thread.thread_id, folder)
    except engine.EngineRejected as exc:
        if exc.code != _ENGINE_CONFLICT:
            raise
        return thread


@router.post("/chat")
async def post_chat(
    body: ChatTarget,
    docs: Annotated[DataStore, Depends(get_document_store)],
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    assets: Annotated[AssetStore, Depends(get_asset_store)],
    owners: Annotated[ThreadOwners, Depends(get_thread_owners)],
    imports: Annotated[ThreadImports, Depends(get_thread_imports)],
    configs: Configs,
) -> OpenedChat:
    """Open the chat of `path` and make its thread the file's active one (`ChatTarget`, `_chat`).

    - Linked Pi session ids become their imported threads first (`_carried_over`), so no file loses its chats
    - A new thread runs role `workbench-<kind>` in the chat's folder and is registered to the user before it is linked
    - The active thread is unlinked and replaced by a new one when the user does not own it or the engine lost it;
      a named one answers 404 instead
    - Engine down answers 503 before any link changes
    - A PDF answers where its extracted text is, or that the extraction is pending (G3)
    - Opens of one file in this process take turns (`_opening`): two tabs opening it at once share one new thread
    """
    chat, pdf_text = await asyncio.to_thread(_prepare_chat, body.path, docs, roots, assets)
    key = chat.file
    links = SessionLinks(docs)

    async with _opening(key):
        link = await asyncio.to_thread(links.of, key, roots)
        link = await _carried_over(key, link, links, owners, imports)
        wanted = None if body.new else body.thread_id or link.active
        thread = None if wanted is None else await _resumable(wanted, owners)
        if thread is None:
            is_named = wanted is not None and wanted == body.thread_id
            if is_named:
                raise HTTPException(status_code=404, detail="Thread not found")
            config = ThreadConfig(role=f"workbench-{chat.kind}", deviations=Deviations.of_model(body.model))
            thread = await engine.create_thread(chat.cwd, config.deviations, role=config.role)
            await asyncio.to_thread(owners.register, thread.thread_id)
            await asyncio.to_thread(configs.create, thread.thread_id, config)
            if wanted is not None:
                await asyncio.to_thread(links.discard, key, wanted)
        else:
            thread = await _in_existing_folder(thread, chat.cwd)
        link = await asyncio.to_thread(links.activate, key, thread.thread_id)
    templates = str(latex_templates.TEMPLATE_SETS) if chat.kind == "latex" else None
    return OpenedChat(
        thread=thread, link=_linked_session(link), kind=chat.kind, cwd=str(chat.cwd), pdf_text=pdf_text, templates=templates
    )


@router.get("/chats")
async def get_chats(
    path: str,
    docs: Annotated[DataStore, Depends(get_document_store)],
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    owners: Annotated[ThreadOwners, Depends(get_thread_owners)],
    imports: Annotated[ThreadImports, Depends(get_thread_imports)],
) -> ChatList:
    """The threads linked to the absolute file, LaTeX project folder or canvas key `path` (`SessionLinks.of`) that the
    user owns and the engine still has, linked Pi sessions as their imported threads; archived ones are left out."""
    key = _link_key(path)
    links = SessionLinks(docs)
    link = await asyncio.to_thread(links.of, key, roots)
    link = await _carried_over(key, link, links, owners, imports)
    owned = set(await asyncio.to_thread(owners.owned))
    linked = await engine.list_threads(thread_id for thread_id in link.sessions if thread_id in owned)
    return ChatList(link=_linked_session(link), threads=[thread for thread in linked if not thread.archived])


@router.post("/chat/informed")
def post_chat_informed(body: ThreadNotice, docs: Annotated[DataStore, Depends(get_document_store)]) -> LinkedSession:
    """The thread `thread_id` knows where the file `path` is now, so its messages stop naming it."""
    return _linked_session(SessionLinks(docs).inform(_link_key(body.path), body.thread_id))
