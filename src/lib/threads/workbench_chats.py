"""The agent chats beside a workbench file: opens, resumes and lists them, each an agent thread linked to its file.

A refusal is `UnsupportedPath`, `PathNotAllowed`, `ChatFileNotFound` or `ChatThreadNotFound`, with a message fit for the user.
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
from lib.content.workbench_links import Link, ThreadLinks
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

ChatKind = Literal["latex", "markdown", "pdf", "canvas", "notebook"]

_ENGINE_CONFLICT = "conflict"  # harness-bridge's `ErrorCode` for a thread in use


class PathNotAllowed(Exception):
    """The path lies outside the user's file roots."""


class ChatFileNotFound(Exception):
    """No file or stored canvas lives at the path."""


class ChatThreadNotFound(Exception):
    """The thread asked for by id is not the user's, or the engine lost it."""


class LinkedSession(BaseModel):
    """The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those
    still to be told the file's new path."""

    session_id: str | None
    session_ids: list[str]
    moved: list[str] = []


class PdfText(BaseModel):
    """The PDF's extracted text: at the absolute `path` when `ready`, still being extracted when `pending`."""

    state: Literal["ready", "pending", "failed"]
    path: str | None = None


class OpenedChat(BaseModel):
    """The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets."""

    thread: engine.ThreadSummary
    link: LinkedSession
    kind: ChatKind
    cwd: str
    pdf_text: PdfText | None = None
    templates: str | None = None


class ChatList(BaseModel):
    """The file's link, and those of its threads that still exist and are not archived, in link order."""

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
        """Open the chat of *path* and make its thread the file's active one.

        - *thread_id* resumes that thread, *new* starts one, otherwise the active thread resumes
        - *model* applies to a new thread only
        - A lost active thread is replaced by a new one, a lost *thread_id* raises `ChatThreadNotFound`
        """
        chat, pdf_text = await asyncio.to_thread(self._prepare, path)
        key = chat.file

        # Two tabs opening one file at once, also in different workers, share one new thread.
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
        """The chats of *path*, an absolute file, LaTeX project folder or canvas key."""
        link = await self._carried_over_link(_link_key(path))
        owned = set(await asyncio.to_thread(self.owners.owned))
        linked = await engine.list_threads(thread_id for thread_id in link.threads if thread_id in owned)
        threads = await user_threads.with_records(self.configs, [thread for thread in linked if not thread.archived])
        return ChatList(link=_linked_session(link), threads=threads)

    def inform(self, path: str, thread_id: str) -> LinkedSession:
        """Record that the thread *thread_id* knows where the file *path* is now."""
        return _linked_session(self._links.inform(_link_key(path), thread_id))

    @property
    def _links(self) -> ThreadLinks:
        return ThreadLinks(self.docs)

    def _prepare(self, path: str) -> tuple[Chat, PdfText | None]:
        """The chat of *path* with its folder made and, for a PDF, its text."""
        chat = _chat_of(path, self.docs, self.roots)
        if chat.cwd.parent == config.WORKBENCH:
            chat.cwd.mkdir(parents=True, exist_ok=True)
        pdf_text = _pdf_text(Path(chat.file), self.assets) if chat.kind == "pdf" else None
        return chat, pdf_text

    async def _carried_over_link(self, key: str) -> Link:
        """The link of *key*, with each Pi session linked before chats were threads replaced by the thread imported from it."""
        link = await asyncio.to_thread(self._links.of, key, self.roots)
        owned = set(await asyncio.to_thread(self.owners.owned))
        unowned = [linked_id for linked_id in link.threads if linked_id not in owned]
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
        """The thread *thread_id*, None when the user does not own it or the engine lost it."""
        try:
            await asyncio.to_thread(self.owners.require, thread_id)
            return await engine.get_thread(thread_id)
        except (ThreadNotOwned, engine.ThreadNotFound):
            return None

    async def _start_thread(self, chat: Chat, model: engine.ModelRef | None) -> engine.ThreadSummary:
        thread_config = ThreadConfig(role=f"workbench-{chat.kind}", deviations=Deviations.of_model(model))
        return await user_threads.start(self.owners, self.configs, chat.cwd, thread_config)


def canvas_key(path: str) -> str | None:
    """*path* as the key of a stored canvas, None when it is none."""
    try:
        key = validate_key(path)
    except InvalidStorageKey:
        return None
    return key if PurePosixPath(key).suffix == ".canvas" else None


def _link_key(path: str) -> str:
    if not PurePosixPath(path).is_absolute() and canvas_key(path) is None:
        raise UnsupportedPath("Path must be absolute or a canvas key")
    return path


def _linked_session(link: Link) -> LinkedSession:
    return LinkedSession(session_id=link.active, session_ids=list(link.threads), moved=list(link.moved))


def _chat_of(path: str, docs: DataStore, roots: FileRoots) -> Chat:
    """The chat of *path*, a file the user may reach, a LaTeX project folder or a canvas key.

    A LaTeX chat runs in the project folder, a notebook's where its kernel runs, any other in the folder of its kind.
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
    """The extracted text of *pdf*, whose extraction starts here when it is missing."""
    content = pdf.read_bytes()
    is_extracted = sync_pdf(assets, pdf.name, content) is not None
    text = _write_text_copy(assets, pdf.name) if is_extracted else None
    if text is None:
        failure = extract_queue.current_failure(pdf.name, hashlib.sha256(content).hexdigest())
        return PdfText(state="pending" if failure is None else "failed")
    return PdfText(state="ready", path=str(text))


def _write_text_copy(assets: AssetStore, name: str) -> Path | None:
    """Write the extracted text of the library PDF *name* to the user's documents, None when there is no text."""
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
    """*thread*, moved to *folder* when its own is gone, as after a project rename. One in use stays where it is."""
    if await asyncio.to_thread(Path(thread.cwd).is_dir):
        return thread
    try:
        return await engine.move_thread(thread.thread_id, folder)
    except engine.EngineRejected as exc:
        if exc.code != _ENGINE_CONFLICT:
            raise
        return thread
