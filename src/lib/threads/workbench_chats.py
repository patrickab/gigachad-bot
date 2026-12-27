"""The agent chats of a workbench file: opening, resuming and listing them (contract workbench-chat).

- `DocumentChats` serves one user; a chat is an agent thread of role `workbench-<kind>` (the role carries the kind's
  prompt), linked to its file in `workbench/chats.json` (`lib.content.workbench_links`, G4)
- A PDF chat gets the path of the PDF's extracted text (G3), a LaTeX chat the folder of the template sets
- A new thread is started by `lib.threads.user_threads`, so it has its owner and config record (its role, a chosen model as
  deviations) before it is linked or answered; a linked id the user does not own is treated like a thread the engine lost
- Pi session ids linked before chats were threads are carried over: each becomes the user's continuable thread recorded
  as imported from the session file named after that id (`lib.threads.thread_imports`); nothing is imported, an id without
  such a record stays linked by its session id
- Project PDFs of one name share the disk path of the library copy, so they also share the threads linked to it
- Refusals are `UnsupportedPath`, `PathNotAllowed`, `ChatFileNotFound` and `ChatThreadNotFound`, their messages fit for
  the user. Engine failures pass through; no chat is unlinked or made active before the engine answered
"""

import asyncio
from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel

import config
from lib.content import extract_queue
from lib.content.attachment_materialize import cached_markdown, extraction_lock
from lib.content.attachments import sync_pdf
from lib.content.workbench import UnsupportedPath, kind_directory, require_kind
from lib.content.workbench_links import Link, SessionLinks
from lib.foundation.file_lock import async_file_lock
from lib.host_files import latex, latex_templates
from lib.host_files.file_roots import FileRoots
from lib.storage.asset_store import AssetStore
from lib.storage.data_store import DataStore, InvalidStorageKey, validate_key
from lib.storage.storage_namespace import library_markdown, pdf_stem
from lib.threads import engine, user_threads
from lib.threads.thread_configs import Deviations, ThreadConfig, ThreadConfigs
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import ThreadNotOwned, ThreadOwners
from lib.threads.workbench_prompts import ChatKind

_ENGINE_CONFLICT = "conflict"  # harness-bridge's `ErrorCode` for a thread that is in use


class PathNotAllowed(Exception):
    """The path lies outside the user's file roots."""


class ChatFileNotFound(Exception):
    """No file or stored canvas lives at the path."""


class ChatThreadNotFound(Exception):
    """The thread asked for by id is not the user's, or the engine lost it."""


class LinkedSession(BaseModel):
    """The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path."""

    session_id: str | None
    session_ids: list[str]
    moved: list[str] = []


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


@dataclass(frozen=True)
class Chat:
    """Where a chat runs: the file (or canvas key) it is about, its kind and its folder."""

    file: str
    kind: ChatKind
    cwd: Path


@dataclass(frozen=True)
class DocumentChats:
    """The chats of one user's workbench files."""

    docs: DataStore
    roots: FileRoots
    assets: AssetStore
    owners: ThreadOwners
    imports: ThreadImports
    configs: ThreadConfigs

    async def open(self, path: str, *, thread_id: str | None, new: bool, model: engine.ModelRef | None) -> OpenedChat:
        """Open the chat of *path* (`_chat_of`) and make its thread the file's active one.

        - *thread_id* resumes that thread, *new* starts one, otherwise the active thread resumes; *model* applies to a new one
        - The active thread is unlinked and replaced by a new one when the user does not own it or the engine lost it;
          a named one raises `ChatThreadNotFound` instead
        - A named thread that began elsewhere (any chat the document is attached to) owes the file's path to its next message
        - Opens of one file take turns across worker processes: two tabs opening it at once share one new thread
        """
        chat, pdf_text = await asyncio.to_thread(self._prepare, path)
        key = chat.file

        async with async_file_lock(f"workbench-chat:{key}"):
            link = await self._carried_over_link(key)
            wanted = None if new else thread_id or link.active
            thread = None if wanted is None else await self._resumable(wanted)
            if thread is None:
                is_named = wanted is not None and wanted == thread_id
                if is_named:
                    raise ChatThreadNotFound("Thread not found")
                thread = await self._start_thread(chat, model)
                if wanted is not None:
                    await asyncio.to_thread(self._links.discard, key, wanted)
            else:
                thread = await _in_existing_folder(thread, chat.cwd)
                (thread,) = await user_threads.with_records(self.configs, [thread])
            is_attached = thread.thread_id == thread_id
            link = await asyncio.to_thread(self._links.activate, key, thread.thread_id, owes_path=is_attached)
        templates = str(latex_templates.TEMPLATE_SETS) if chat.kind == "latex" else None
        return OpenedChat(
            thread=thread, link=_linked_session(link), kind=chat.kind, cwd=str(chat.cwd), pdf_text=pdf_text, templates=templates
        )

    async def of(self, path: str) -> ChatList:
        """The threads linked to the absolute file, LaTeX project folder or canvas key *path* (`SessionLinks.of`) that the
        user owns and the engine still has, linked Pi sessions as their imported threads; archived ones are left out."""
        link = await self._carried_over_link(_link_key(path))
        owned = set(await asyncio.to_thread(self.owners.owned))
        linked = await engine.list_threads(thread_id for thread_id in link.sessions if thread_id in owned)
        threads = await user_threads.with_records(self.configs, [thread for thread in linked if not thread.archived])
        return ChatList(link=_linked_session(link), threads=threads)

    def inform(self, path: str, thread_id: str) -> LinkedSession:
        """Record that the thread *thread_id* knows where the file *path* is now."""
        return _linked_session(self._links.inform(_link_key(path), thread_id))

    @property
    def _links(self) -> SessionLinks:
        return SessionLinks(self.docs)

    def _prepare(self, path: str) -> tuple[Chat, PdfText | None]:
        """The chat of *path* with its folder made and, for a PDF, its text."""
        chat = _chat_of(path, self.docs, self.roots)
        if chat.cwd.parent == config.WORKBENCH:
            chat.cwd.mkdir(parents=True, exist_ok=True)
        pdf_text = _pdf_text(Path(chat.file), self.assets) if chat.kind == "pdf" else None
        return chat, pdf_text

    async def _carried_over_link(self, key: str) -> Link:
        """The link of *key* with every Pi session id stored before chats were threads replaced by the thread recorded as
        imported from that session, stored so. An id with no such thread of the user's stays."""
        link = await asyncio.to_thread(self._links.of, key, self.roots)
        owned = set(await asyncio.to_thread(self.owners.owned))
        unowned = [linked_id for linked_id in link.sessions if linked_id not in owned]
        if not unowned:
            return link
        originals = await asyncio.to_thread(self.imports.of_originals, unowned)
        renamed = {
            session_id: imported.thread_id
            for session_id, imported in originals
            if imported.continuable and imported.thread_id in owned
        }
        if not renamed:
            return link
        return await asyncio.to_thread(self._links.rename, key, renamed)

    async def _resumable(self, thread_id: str) -> engine.ThreadSummary | None:
        """The thread *thread_id* when the user owns it and the engine still has it, else None. Engine down raises."""
        try:
            await asyncio.to_thread(self.owners.require, thread_id)
            return await engine.get_thread(thread_id)
        except (ThreadNotOwned, engine.ThreadNotFound):
            return None

    async def _start_thread(self, chat: Chat, model: engine.ModelRef | None) -> engine.ThreadSummary:
        """A new thread of role `workbench-<kind>` in the chat's folder."""
        thread_config = ThreadConfig(role=f"workbench-{chat.kind}", deviations=Deviations.of_model(model))
        return await user_threads.start(self.owners, self.configs, chat.cwd, thread_config)


def canvas_key(path: str) -> str | None:
    """*path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves rewrite."""
    try:
        key = validate_key(path)
    except InvalidStorageKey:
        return None
    return key if PurePosixPath(key).suffix == ".canvas" else None


def _link_key(path: str) -> str:
    """*path*, `UnsupportedPath` unless it is absolute or a stored canvas key (`canvas_key`)."""
    if not PurePosixPath(path).is_absolute() and canvas_key(path) is None:
        raise UnsupportedPath("Path must be absolute or a canvas key")
    return path


def _linked_session(link: Link) -> LinkedSession:
    return LinkedSession(session_id=link.active, session_ids=list(link.sessions), moved=list(link.moved))


def _chat_of(path: str, docs: DataStore, roots: FileRoots) -> Chat:
    """The chat of *path*, validated: `UnsupportedPath` for a relative path or a file the workbench does not chat about,
    `PathNotAllowed` outside the file roots, `ChatFileNotFound` when missing.

    - A canvas (stored or on disk), Markdown and PDF chat in their kind's directory, created when missing
    - A LaTeX file chats in its project folder, a LaTeX project folder in itself (it holds a `.tex`)
    - A notebook chats where its kernel runs
    """
    if not PurePosixPath(path).is_absolute():
        canvas = canvas_key(path)
        if canvas is None:
            raise UnsupportedPath("Path must be absolute or a canvas key")
        if not docs.is_file(canvas):
            raise ChatFileNotFound("Canvas not found")
        return Chat(file=canvas, kind="canvas", cwd=kind_directory(config.WORKBENCH, "canvas"))
    if Path(path).is_dir():
        folder = _allowed_folder(path, roots)
        if not any(folder.glob("*.tex")):
            raise UnsupportedPath("The folder is no LaTeX project")
        return Chat(file=str(folder), kind="latex", cwd=folder)
    file = _allowed_file(path, roots)
    if file.suffix == ".canvas":
        return Chat(file=str(file), kind="canvas", cwd=kind_directory(config.WORKBENCH, "canvas"))
    if file.suffix.lower() == ".ipynb":
        return Chat(file=str(file), kind="notebook", cwd=roots.notebook_directory(file))
    kind = require_kind(file)
    if kind == "latex":
        return Chat(file=str(file), kind=kind, cwd=latex.project_of(file, ceiling=roots.ceiling_of(file)).folder)
    return Chat(file=str(file), kind=kind, cwd=kind_directory(config.WORKBENCH, kind))


def _allowed_folder(path: str, roots: FileRoots) -> Path:
    try:
        return roots.resolve_folder(path)
    except ValueError as exc:
        raise PathNotAllowed("Unknown folder") from exc


def _allowed_file(path: str, roots: FileRoots) -> Path:
    try:
        return roots.resolve(path)
    except ValueError as exc:
        raise PathNotAllowed("Unknown file path") from exc
    except FileNotFoundError as exc:
        raise ChatFileNotFound("File not found") from exc


def _pdf_text(pdf: Path, assets: AssetStore) -> PdfText:
    """The PDF's MinerU markdown on disk (`<Documents>/Mineru/<stem>.md`), written when missing or stale. Pending
    while it is extracted, queued here when needed, and failed when that extraction failed recently."""
    content = pdf.read_bytes()
    is_extracted = sync_pdf(assets, pdf.name, content) is not None
    text = _write_text_copy(assets, pdf.name) if is_extracted else None
    if text is None:
        failure = extract_queue.current_failure(pdf.name, hashlib.sha256(content).hexdigest())
        return PdfText(state="pending" if failure is None else "failed")
    return PdfText(state="ready", path=str(text))


def _write_text_copy(assets: AssetStore, name: str) -> Path | None:
    """Bring `<Documents>/Mineru/<stem>.md` up to the cached markdown of the library PDF *name*, None when there is none."""
    key = library_markdown(pdf_stem(name))
    copy = config.DOCUMENTS / key
    # Replacing the PDF drops its markdown and the copy under this lock: an unlocked write could bring old text back.
    with extraction_lock(name):
        markdown = cached_markdown(assets, name)
        if markdown is None:
            return None
        if not copy.is_file() or copy.read_text(encoding="utf-8") != markdown:
            assets.mirror(assets.read(key), config.DOCUMENTS)
    return copy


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
