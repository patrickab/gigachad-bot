"""Neovim in the browser: each `WS /api/neovim/session` runs one `nvim` on the host, for logins with host access.

Binary frames carry terminal bytes, text frames JSON messages named by `type`. Line numbers are 1-based.
- Received: `OpenMessage` first, then the `_Control` messages. One that fits no model is ignored
- Sent as questions, answered by `ReplyMessage`: `save {id, path, content, base}`, where `base` is the stored text `content` was
  made from, and `clipboard_read {id, path}`
- Sent as answers: `open_failed {path, message}` and `written {path, error}`, null when everything is stored
- Sent as it happens: `yank {content}`, `selection {path, start_line, end_line, text}`, `switched {path}` when Neovim itself showed
  another file, `run_cell {path, line}`, `forward_search {path, line}`, `unsaved {path, content}`, null once all is saved, `leave`
  for Esc in normal mode and `exit {code}`

Unsaved edits are lost when the connection ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import APIRouter, Depends, WebSocket
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator
from starlette import status
from starlette.websockets import WebSocketState

from backend.identity import RequestIdentity, get_request_identity
from backend.routes.deps import get_file_roots
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket
from lib.host_files.file_roots import FileRoots
from lib.host_programs.neovim_session import ClipboardError, NeovimSession, is_neovim_installed

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/neovim", tags=["neovim"])

_SAVE_TIMEOUT_SECONDS = 60


class OpenMessage(BaseModel):
    """The document to edit.

    - `path`: absolute for a file, a logical key for a stored document
    - `base_content`: shown read-only beside the document, as a diff
    - `ask_keymap`: visual-mode `<leader>a` sends `selection`
    - `notebook`: `content` is the text of the notebook `<notebook>.ipynb`, `path` that name with a further extension
      (`<notebook>.ipynb.py`), at which no file is read or written
    """

    path: str
    filename: str
    content: str
    base_content: str | None = None
    ask_keymap: bool = False
    notebook: bool = False
    rows: int = Field(ge=1, le=1000)
    cols: int = Field(ge=1, le=1000)


class _Control(BaseModel):
    model_config = ConfigDict(strict=True)


class ResizeMessage(_Control):
    type: Literal["resize"]
    rows: int
    cols: int


class ReplyMessage(_Control):
    """The answer to question `id`: `saved` with `content` or `error`, `clipboard` with `text` or `error`.

    A text ending in a newline pastes linewise. After an `error` Neovim pastes its last copy.
    """

    model_config = ConfigDict(extra="allow")

    type: Literal["saved", "clipboard"]
    id: int


class SetContentMessage(_Control):
    """The file *path* changed on disk: its buffer takes `content`, merged into unsaved edits, and keeps the cursor."""

    type: Literal["set_content"]
    content: str
    path: str


class EditContentMessage(_Control):
    """An edit of *path* from `base`, its text with unsaved edits, to `content`: the buffer takes it as unsaved too."""

    type: Literal["edit_content"]
    content: str
    base: str
    path: str


class WriteMessage(_Control):
    """Save the buffer of *path* like `:w` when it has unsaved edits, answered by `written`."""

    type: Literal["write"]
    path: str


class OpenFileMessage(_Control):
    """Show the file *path*, with `line` the cursor goes there, at the 0-based byte `column`. Saves nothing."""

    type: Literal["open_file"]
    path: str
    line: int | None = None
    column: int = 0

    @field_validator("line", mode="before")
    @classmethod
    def _positive_line(cls, line: object) -> int | None:
        return line if type(line) is int and line > 0 else None

    @field_validator("column", mode="before")
    @classmethod
    def _positive_column(cls, column: object) -> int:
        return column if type(column) is int and column > 0 else 0


class ShowPassageMessage(_Control):
    """Show a text of *path* like a visual selection without moving the cursor; without `first` and `last` it ends."""

    type: Literal["show_passage"]
    path: str
    # 0-based row and byte column, `last` exclusive
    first: tuple[int, int] | None = None
    last: tuple[int, int] | None = None


class RenamedMessage(_Control):
    """The file of buffer `from` is now *path*, its unsaved edits stay. The text of a notebook stays one, see `OpenMessage`."""

    type: Literal["renamed"]
    old_path: str = Field(alias="from")
    path: str


class InsertLinesMessage(_Control):
    """Put the lines of `text` below the cursor, which moves to the first one."""

    type: Literal["insert_lines"]
    text: str


class InsertFrameMessage(_Control):
    """Put the beamer frame `text` after the frame around the cursor, else below the cursor."""

    type: Literal["insert_frame"]
    text: str


class InsertImageMessage(_Control):
    """Put *path* in the cursor line's first `example-image` placeholder, else the lines of `reference` below the cursor."""

    type: Literal["insert_image"]
    path: str
    reference: str


class BackgroundMessage(_Control):
    type: Literal["background"]
    light: bool


class ShowErrorMessage(_Control):
    """Neovim shows `text` as an error."""

    type: Literal["message"]
    text: str


_CONTROL_MESSAGES: TypeAdapter[_Control] = TypeAdapter(
    Annotated[
        ResizeMessage
        | ReplyMessage
        | SetContentMessage
        | EditContentMessage
        | WriteMessage
        | OpenFileMessage
        | ShowPassageMessage
        | RenamedMessage
        | InsertLinesMessage
        | InsertFrameMessage
        | InsertImageMessage
        | BackgroundMessage
        | ShowErrorMessage,
        Field(discriminator="type"),
    ]
)
# Handled before the next message is read: the latest theme wins, and what follows a file reaches Neovim after it
_IN_ORDER = (BackgroundMessage, OpenFileMessage, RenamedMessage)

_NOTEBOOK_TEXT = re.compile(r"(?P<notebook>.+\.ipynb)\.[A-Za-z0-9]{1,8}")


def working_directory(roots: FileRoots, path: str) -> Path:
    """The mounted root that holds the document *path*, else the home directory."""
    if Path(path).is_absolute():
        with contextlib.suppress(ValueError):
            return roots.root_of(path)
    return Path.home()


def disk_file(roots: FileRoots, path: str) -> Path | None:
    """The readable file of the document *path*, None for a logical key and a path outside the file roots."""
    if not Path(path).is_absolute():
        return None
    try:
        return roots.resolve(path)
    except (OSError, RuntimeError, ValueError):  # RuntimeError: a symlink loop
        return None


def notebook_buffer(roots: FileRoots, path: str) -> Path | None:
    """The resolved name for the notebook text *path*, None unless a readable notebook lies beside it."""
    match = _NOTEBOOK_TEXT.fullmatch(path)
    if match is None:
        return None
    notebook = disk_file(roots, match["notebook"])
    return None if notebook is None else notebook.with_name(notebook.name + path[match.end("notebook") :])


class SaveFailed(RuntimeError):
    """The browser could not persist a `:w`."""


class _BrowserSaves:
    """Has the browser store a `:w` and read its clipboard, and tells it what happens in Neovim."""

    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._pending: dict[int, asyncio.Future[dict]] = {}
        self._next_id = 0
        # One queue: a task per frame could reorder them
        self._notices: asyncio.Queue[dict] = asyncio.Queue()

    async def _ask(self, frame: dict, seconds: float | None = None) -> dict:
        """The browser's reply to *frame*."""
        self._next_id += 1
        request_id = self._next_id
        reply = self._pending[request_id] = asyncio.get_running_loop().create_future()
        try:
            await self._websocket.send_json({**frame, "id": request_id})
            return await asyncio.wait_for(reply, seconds)
        finally:
            self._pending.pop(request_id, None)

    async def save(self, path: str, text: str, base: str) -> str:
        frame = {"type": "save", "path": path, "content": text, "base": base}
        result = await self._ask(frame, _SAVE_TIMEOUT_SECONDS)
        if result.get("error"):
            raise SaveFailed(str(result["error"]))
        return str(result.get("content", text))

    async def read_clipboard(self, path: str) -> str:
        """The text to paste into *path*, a `ClipboardError` when the browser cannot read it."""
        reply = await self._ask({"type": "clipboard_read", "path": path})
        if reply.get("error"):
            raise ClipboardError(str(reply["error"]))
        text = reply.get("text")
        return text if isinstance(text, str) else ""

    def notify(self, event_type: str, **fields: object) -> None:
        self._notices.put_nowait({"type": event_type, **fields})

    async def relay_notices(self) -> None:
        while True:
            await self._websocket.send_json(await self._notices.get())

    def resolve(self, request_id: int, reply: dict) -> None:
        pending = self._pending.get(request_id)
        if pending is not None and not pending.done():
            pending.set_result(reply)


async def _relay_output(websocket: WebSocket, session: NeovimSession) -> None:
    while (output := await session.read_output()) is not None:
        await websocket.send_bytes(output)
    await websocket.send_json({"type": "exit", "code": await session.wait()})


async def _guarded(what: str, work: Coroutine[None, None, None]) -> None:
    """Await *work*; when it fails, log that Neovim could not *what*."""
    try:
        await work
    except (RuntimeError, ConnectionError, TimeoutError) as exc:
        log.warning("Neovim could not %s: %s", what, exc)


async def _open_file(session: NeovimSession, saves: _BrowserSaves, message: OpenFileMessage, disk_path: Path | None) -> None:
    try:
        await session.open_file(message.path, disk_path, message.line, message.column)
    except (RuntimeError, ConnectionError, TimeoutError) as exc:
        log.warning("Neovim could not open %s: %s", message.path, exc)
        saves.notify("open_failed", path=message.path, message=str(exc))


async def _write(session: NeovimSession, saves: _BrowserSaves, path: str) -> None:
    try:
        error = await session.write(path)
    except (RuntimeError, ConnectionError, TimeoutError) as exc:
        error = str(exc) or "Neovim did not answer"
    saves.notify("written", path=path, error=error)


async def _relay_input(websocket: WebSocket, session: NeovimSession, saves: _BrowserSaves, roots: FileRoots) -> None:
    # Work can wait for a running `:w`, whose answer arrives on this socket: awaited here it would never end
    updates: set[asyncio.Task] = set()

    def beside_relay(work: Coroutine[None, None, None]) -> None:
        update = asyncio.create_task(work)
        updates.add(update)
        update.add_done_callback(updates.discard)

    # Neovim answers nothing while it waits for a key (after `r`), so only the latest passage is shown once it does
    latest_passage: ShowPassageMessage | None = None
    is_showing_passages = False

    async def show_passages() -> None:
        nonlocal latest_passage, is_showing_passages
        try:
            while (message := latest_passage) is not None:
                latest_passage = None
                passage = (message.first, message.last) if message.first and message.last else None
                await _guarded("show the passage", session.show_passage(message.path, passage))
        finally:
            is_showing_passages = False

    def show_passage(message: ShowPassageMessage) -> None:
        nonlocal latest_passage, is_showing_passages
        latest_passage = message
        if not is_showing_passages:
            is_showing_passages = True
            beside_relay(show_passages())

    async def open_file(message: OpenFileMessage) -> None:
        disk_path = await asyncio.to_thread(disk_file, roots, message.path)
        beside_relay(_open_file(session, saves, message, disk_path))

    async def rename(message: RenamedMessage) -> None:
        find_target = notebook_buffer if session.is_notebook_text(message.old_path) else disk_file
        target = await asyncio.to_thread(find_target, roots, message.path)
        beside_relay(_guarded("take the renamed file", session.rename(message.old_path, message.path, target)))

    handlers: dict[type[BaseModel], Callable[[Any], Coroutine[None, None, None] | None]] = {
        ResizeMessage: lambda message: session.resize(message.rows, message.cols),
        ReplyMessage: lambda message: saves.resolve(message.id, message.model_extra or {}),
        SetContentMessage: lambda message: _guarded("take the changed file", session.set_text(message.content, message.path)),
        EditContentMessage: lambda message: _guarded("take the edit", session.take_edit(message.content, message.base, message.path)),
        WriteMessage: lambda message: _write(session, saves, message.path),
        OpenFileMessage: open_file,
        RenamedMessage: rename,
        ShowPassageMessage: show_passage,
        InsertLinesMessage: lambda message: _guarded("take the inserted lines", session.insert_lines(message.text)),
        InsertFrameMessage: lambda message: _guarded("take the inserted slide", session.insert_frame(message.text)),
        InsertImageMessage: lambda message: _guarded("take the image", session.insert_image(message.path, message.reference)),
        BackgroundMessage: lambda message: _guarded("take the theme", session.set_background(message.light)),
        ShowErrorMessage: lambda message: _guarded("show the message", session.show_error(message.text)),
    }
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            if message.get("bytes") is not None:
                session.write_input(message["bytes"])
                continue
            try:
                control = _CONTROL_MESSAGES.validate_json(message.get("text") or "")
            except ValidationError:
                continue
            work = handlers[type(control)](control)
            if work is None:
                continue
            if isinstance(control, _IN_ORDER):
                await work
            else:
                beside_relay(work)
    finally:
        for update in updates:
            update.cancel()


async def _run(websocket: WebSocket, session: NeovimSession, roots: FileRoots, *, ask_keymap: bool) -> None:
    """Relay until `nvim` exits, the browser leaves, or the save hook cannot be installed."""
    saves = _BrowserSaves(websocket)
    relays = [
        asyncio.create_task(_relay_output(websocket, session)),
        asyncio.create_task(_relay_input(websocket, session, saves, roots)),
        asyncio.create_task(saves.relay_notices()),
    ]
    # Input flows while connecting: the user's config may prompt at startup
    connecting = asyncio.create_task(
        session.connect(
            save=saves.save,
            on_yank=lambda text: saves.notify("yank", content=text),
            on_selection=(lambda selection: saves.notify("selection", **selection)) if ask_keymap else None,
            on_switched=lambda path: saves.notify("switched", path=path),
            read_clipboard=saves.read_clipboard,
            on_run_cell=lambda path, line: saves.notify("run_cell", path=path, line=line),
            on_leave=lambda: saves.notify("leave"),
            on_forward_search=lambda path, line: saves.notify("forward_search", path=path, line=line),
            on_unsaved=lambda path, text: saves.notify("unsaved", path=path, content=text),
        )
    )
    try:
        done, _ = await asyncio.wait([*relays, connecting], return_when=asyncio.FIRST_COMPLETED)
        if connecting in done and connecting.exception() is not None:
            log.warning("Neovim save hook failed: %s", connecting.exception())
            return
        await asyncio.wait(relays, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in (*relays, connecting):
            task.cancel()
        await asyncio.gather(*relays, connecting, return_exceptions=True)


@router.websocket("/session")
async def neovim_session(
    websocket: WebSocket,
    identity: RequestIdentity = Depends(get_request_identity),
    roots: FileRoots = Depends(get_file_roots),
) -> None:
    if not is_allowed_websocket(websocket, identity) or not is_neovim_installed():
        await websocket.close(code=POLICY_VIOLATION)
        return
    await websocket.accept()
    try:
        opening = OpenMessage.model_validate(await websocket.receive_json())
    except (ValidationError, ValueError):
        await websocket.close(code=status.WS_1003_UNSUPPORTED_DATA)
        return
    notebook = await asyncio.to_thread(notebook_buffer, roots, opening.path) if opening.notebook else None
    if opening.notebook and notebook is None:
        await websocket.close(code=status.WS_1003_UNSUPPORTED_DATA)
        return
    disk_path = None if opening.notebook else await asyncio.to_thread(disk_file, roots, opening.path)
    session = NeovimSession.spawn(
        opening.filename,
        opening.content,
        base_content=opening.base_content,
        rows=opening.rows,
        cols=opening.cols,
        cwd=await asyncio.to_thread(working_directory, roots, opening.path),
        disk_path=disk_path,
        path=opening.path,
        notebook=notebook,
    )
    try:
        await _run(websocket, session, roots, ask_keymap=opening.ask_keymap)
    finally:
        await session.close()
        if websocket.client_state == WebSocketState.CONNECTED:
            with contextlib.suppress(RuntimeError):
                await websocket.close()
