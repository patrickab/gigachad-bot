"""Neovim sessions in a terminal that edit private copies of documents and hand every save back to the caller."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from lib.foundation.process_owner import owned_environment
from lib.foundation.text_merge import TextMergeError, is_same_text, merge_theirs
from lib.host_files.tex_source import fill_placeholder, frame_insertion
from lib.host_programs.neovim_rpc import SETUP_LUA, NeovimRpc, NeovimRpcError
from lib.host_programs.pty_process import PtyProcess, terminal_environment

SaveDocument = Callable[[str, str, str], Awaitable[str]]
YankText = Callable[[str], None]
Selection = dict[str, int | str]
SelectLines = Callable[[Selection], None]
SwitchDocument = Callable[[str], None]
ReadClipboard = Callable[[str], Awaitable[str]]
RunCell = Callable[[str, int], None]
ForwardSearch = Callable[[str, int], None]
UnsavedText = Callable[[str, str | None], None]

# A keymap with a `suffix` applies only to documents whose path ends in it
_KEYMAPS = (
    {"mode": "x", "lhs": "<leader>a", "event": "selection"},
    {"mode": "n", "lhs": "<leader>v", "event": "forward_search", "suffix": ".tex"},
)

_STARTUP_SECONDS = 15
_RPC_SECONDS = 10
# Keystrokes arriving between reading a buffer and changing it make an attempt fail
_SET_TEXT_ATTEMPTS = 5
_INSERT_ATTEMPTS = 2
# The browser may be asking the user for permission first
_CLIPBOARD_SECONDS = 15


def is_neovim_installed() -> bool:
    """Whether `nvim` is on PATH and the user has a config for it."""
    config_dir = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "nvim"
    return shutil.which("nvim") is not None and config_dir.is_dir()


def _document_name(filename: str) -> str:
    name = Path(filename).name
    return name if name not in {"", ".", ".."} else "document.md"


def _buffer_lines(text: str) -> list[str]:
    """Split *text* as Neovim does: a final newline starts no empty line."""
    return text.removesuffix("\n").split("\n")


def _private_copy(directory: Path, filename: str, content: str) -> Path:
    directory.mkdir()
    document = directory / _document_name(filename)
    document.write_text(content, encoding="utf-8", newline="")
    return document


def _read_for_opening(file: Path) -> str:
    try:
        return file.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"{file.name} is not UTF-8 text") from exc
    except OSError as exc:
        raise RuntimeError(f"cannot read {file.name}: {exc}") from exc


class ClipboardError(RuntimeError):
    """The clipboard could not be read, Neovim shows the message."""


async def _read_clipboard(read: ReadClipboard, path: str) -> dict[str, str]:
    """Answer Neovim's `paste` request with `{"text"}` or `{"error"}`."""
    try:
        return {"text": await asyncio.wait_for(read(path), _CLIPBOARD_SECONDS)}
    except TimeoutError:
        return {"error": "Clipboard did not answer"}
    except ClipboardError as exc:
        return {"error": str(exc)}


@dataclass(frozen=True)
class _PrivateCopy:
    """A document's own file in the session directory; `disk_path` is the real file it was copied from."""

    name: Path
    disk_path: Path | None

    def disk_text(self) -> str | None:
        """Current text at `disk_path`, None without one or once it was deleted."""
        if self.disk_path is None:
            return None
        try:
            return self.disk_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"{self.disk_path.name} on disk is not UTF-8 text, nothing written") from exc
        except OSError as exc:
            raise RuntimeError(f"cannot read {self.disk_path.name} on disk to merge with it, nothing written: {exc}") from exc

    def renamed(self, path: str, disk_path: Path | None) -> _PrivateCopy:
        return _PrivateCopy(self.name.with_name(_document_name(path)), disk_path)

    def discard(self) -> None:
        self.name.unlink(missing_ok=True)


@dataclass(frozen=True)
class _NotebookText:
    """The virtual file name of a notebook's text: nothing is read from, written to or deleted there."""

    name: Path

    def disk_text(self) -> str | None:
        return None

    def renamed(self, path: str, name: Path | None) -> _NotebookText:
        if name is None:
            raise RuntimeError(f"{_document_name(path)} is no notebook text")
        return _NotebookText(name)

    def discard(self) -> None:
        pass


@dataclass
class _Document:
    """An open document; `base` is the text Neovim and the stored file last agreed on."""

    path: str
    backing: _PrivateCopy | _NotebookText
    base: str
    saves: int = 0
    # Keeps a save and a change from elsewhere from interleaving
    sync: asyncio.Lock = field(default_factory=asyncio.Lock)


class NeovimSession:
    """One `nvim` process editing temporary copies of documents, each identified by its app path."""

    def __init__(self, terminal: PtyProcess, workdir: Path, first: _Document, *, baseline: Path | None = None) -> None:
        self._documents = {first.path: first}
        self._copies = 1
        # Two opens of one document must not both add it
        self._opening = asyncio.Lock()
        self._baseline = baseline
        self._terminal = terminal
        self._workdir = workdir
        self._rpc: NeovimRpc | None = None
        # Applied after setup, so the user's config cannot override it
        self._background: str | None = None
        # Set once the save hook is installed
        self._ready = asyncio.Event()
        self._loop = asyncio.get_running_loop()

    @classmethod
    def spawn(
        cls,
        filename: str,
        content: str,
        *,
        rows: int,
        cols: int,
        cwd: Path,
        base_content: str | None = None,
        disk_path: Path | None = None,
        path: str | None = None,
        notebook: Path | None = None,
    ) -> NeovimSession:
        """Start `nvim` in *cwd* on a private copy of *content*, diffed against a read-only *base_content* when given.

        Call from a running event loop.

        - *path* identifies the document in later calls, default *filename*
        - `:w` merges later changes of the file at *disk_path*
        - *notebook*, the virtual name of a notebook's text, names the buffer instead of a private copy and makes
          `<S-CR>`/`<C-CR>` run cells
        """
        workdir = Path(tempfile.mkdtemp(prefix="gigachad-nvim-"))
        if notebook is None:
            backing: _PrivateCopy | _NotebookText = _PrivateCopy(_private_copy(workdir / "0", filename, content), disk_path)
            start = backing.name
        else:
            backing = _NotebookText(notebook)
            # Without a file, a user config would restore a session or show a start screen
            start = workdir / "start"
            start.touch()
        first = _Document(path or filename, backing, content)
        baseline: Path | None = None
        if base_content is not None:
            (workdir / "base").mkdir()
            baseline = workdir / "base" / _document_name(filename)
            baseline.write_text(base_content, encoding="utf-8", newline="")
        try:
            terminal = PtyProcess.spawn(
                ["nvim", "-n", "--listen", str(workdir / "rpc.sock"), str(start)],
                cwd=cwd,
                rows=rows,
                cols=cols,
                env=owned_environment(terminal_environment()),
            )
        except BaseException:
            shutil.rmtree(workdir, ignore_errors=True)
            raise
        return cls(terminal, workdir, first, baseline=baseline)

    async def connect(
        self,
        save: SaveDocument,
        on_yank: YankText,
        on_selection: SelectLines | None = None,
        on_switched: SwitchDocument | None = None,
        read_clipboard: ReadClipboard | None = None,
        on_run_cell: RunCell | None = None,
        on_leave: Callable[[], None] | None = None,
        on_forward_search: ForwardSearch | None = None,
        on_unsaved: UnsavedText | None = None,
    ) -> None:
        """Finish starting Neovim and route its events to the callbacks.

        - *save*`(path, text, base)` serves `:w`: it stores *text*, made from *base*, and returns what was stored
        - *on_yank* gets yanked and deleted text
        - *on_selection* enables visual-mode `<leader>a`, it gets `{"path", "start_line", "end_line", "text"}`
        - *on_switched* gets the path of a document Neovim itself showed (`:b`), not one `open_file` showed
        - *read_clipboard*`(path)` answers pastes from `+` and `*`; on `ClipboardError` or no answer Neovim pastes its last copy
        - *on_run_cell* gets the path and 1-based cursor line of a cell run, after its save
        - *on_leave* hears `<Esc>` in normal mode
        - *on_forward_search* enables normal-mode `<leader>v` in `.tex` documents, it gets the path and 1-based cursor line
        - *on_unsaved* gets the path and text of a Markdown document with unsaved edits, and None once there are none
        """

        notifications: dict[str, Callable[..., None]] = {
            event: callback
            for event, callback in (
                ("yank", on_yank),
                ("selection", on_selection),
                ("switched", on_switched),
                ("leave", on_leave),
                ("run_cell", on_run_cell),
                ("forward_search", on_forward_search),
                ("unsaved", on_unsaved),
            )
            if callback is not None
        }
        requests: dict[str, Callable[..., Awaitable[object]]] = {"save": partial(self._save, save), "base": self._base}
        if read_clipboard is not None:
            requests["paste"] = partial(_read_clipboard, read_clipboard)

        async def handle_request(method: str, params: list) -> object:
            if (answer := requests.get(method)) is None:
                raise NeovimRpcError(f"Unknown request {method!r}")
            return await answer(*params)

        def handle_notification(method: str, params: list) -> None:
            if (callback := notifications.get(method)) is not None:
                callback(*params)

        socket_path = self._workdir / "rpc.sock"
        deadline = self._loop.time() + _STARTUP_SECONDS
        while not socket_path.exists():
            if (code := self._terminal.returncode) is not None:
                raise RuntimeError(f"Neovim exited during startup with code {code}")
            if self._loop.time() > deadline:
                raise TimeoutError("Neovim did not open its RPC socket")
            await asyncio.sleep(0.02)
        reader, writer = await asyncio.open_unix_connection(str(socket_path))
        self._rpc = NeovimRpc(reader, writer, handle_request, handle_notification)
        channel, _ = await asyncio.wait_for(self._rpc.request("nvim_get_api_info"), _STARTUP_SECONDS)
        while not await asyncio.wait_for(self._rpc.request("nvim_eval", "v:vim_did_enter"), _STARTUP_SECONDS):
            if self._loop.time() > deadline + _STARTUP_SECONDS:
                raise TimeoutError("Neovim did not finish starting")
            await asyncio.sleep(0.02)  # config and plugins still loading, FileType handlers not registered yet
        first = next(iter(self._documents.values()))
        options = {
            "channel": channel,
            "first_path": str(first.backing.name),
            "first_id": first.path,
            "base_path": str(self._baseline) if self._baseline is not None else None,
            "keymaps": [keymap for keymap in _KEYMAPS if keymap["event"] in notifications],
            "own_clipboard": read_clipboard is not None,
            "notebook": isinstance(first.backing, _NotebookText),
        }
        setup = self._rpc.request("nvim_exec_lua", SETUP_LUA, [options])
        await asyncio.wait_for(setup, _STARTUP_SECONDS)
        self._ready.set()
        if self._background is not None:
            await self._apply_background()

    async def open_file(self, path: str, disk_path: Path | None, line: int | None = None, column: int = 0) -> None:
        """Show the document *path*, loading it from *disk_path* when it is not open yet.

        With *line* (1-based) the cursor goes there and to byte *column* (0-based). Nothing is saved. Raises `RuntimeError`
        when *disk_path* is missing, unreadable or not UTF-8 text.
        """
        async with self._opening:
            if not (path in self._documents and await self._lua("return _G.gigachad_show(...)", path)):
                self._forget(path)  # Neovim lost the buffer (`:bdelete`), the copy is stale
                if disk_path is None:
                    raise RuntimeError(f"{_document_name(path)} is not a readable file")
                content = await asyncio.to_thread(_read_for_opening, disk_path)
                copy = _PrivateCopy(_private_copy(self._workdir / str(self._copies), path, content), disk_path)
                document = _Document(path, copy, content)
                self._copies += 1
                await self._lua("return _G.gigachad_open(...)", str(copy.name), path)
                self._documents[path] = document
            if line is not None:
                await self._lua("return _G.gigachad_goto_line(...)", line, column)

    async def set_text(self, content: str, path: str) -> None:
        """Show *content*, changed elsewhere, in the buffer of *path*, merged into any unsaved edits.

        A line both changed takes *content*'s. Does nothing when the document is not open.
        """
        document = self._documents.get(path)
        if document is None:
            return
        base, saves = document.base, document.saves
        async with document.sync:
            for _ in range(_SET_TEXT_ATTEMPTS):
                state = await self._buffer_state(document.path)
                if document.saves == saves:
                    merge = state["modified"]
                    text = await asyncio.to_thread(merge_theirs, document.base, state["text"], content) if merge else content
                    dirty, agreed = not is_same_text(text, content) if merge else None, content
                else:
                    # A save ran meanwhile: its stored text and *content* both grew from the old `base`
                    text = await asyncio.to_thread(merge_theirs, base, state["text"], content)
                    dirty, agreed = not is_same_text(text, document.base), document.base
                if await self._lua("return _G.gigachad_set_text(...)", document.path, text, state["tick"], dirty):
                    document.base = agreed
                    return
        raise RuntimeError("Neovim buffer kept changing, the changed file was not applied")

    async def take_edit(self, content: str, base: str, path: str) -> None:
        """Merge the edit from *base* to *content* into the buffer of *path* without saving it.

        A line both changed takes the edit's.
        """
        document = self._documents.get(path)
        if document is None:
            return
        async with document.sync:
            for _ in range(_SET_TEXT_ATTEMPTS):
                state = await self._buffer_state(document.path)
                text = await asyncio.to_thread(merge_theirs, base, state["text"], content)
                dirty = not is_same_text(text, document.base)
                if await self._lua("return _G.gigachad_set_text(...)", document.path, text, state["tick"], dirty):
                    return
        raise RuntimeError("Neovim buffer kept changing, the edit was not applied")

    async def write(self, path: str) -> str | None:
        """Save the unsaved edits of document *path*; return why it failed, else None."""
        document = self._documents.get(path)
        if document is None:
            return None
        async with document.sync:
            pass  # edits that came before are in the buffer now; the save itself takes the lock
        failure = await self._lua("return _G.gigachad_write(...)", path)
        return None if failure is None else str(failure)

    def is_notebook_text(self, path: str) -> bool:
        document = self._documents.get(path)
        return document is not None and isinstance(document.backing, _NotebookText)

    async def rename(self, old_path: str, path: str, target: Path | None) -> None:
        """Continue the document *old_path* as the renamed file *path*, keeping text, cursor and unsaved edits.

        *target* is the renamed file on disk, or the new virtual name of a notebook's text. Does nothing when *old_path* is
        not open.
        """
        document = self._documents.get(old_path)
        if document is None:
            return
        if path != old_path and path in self._documents:
            raise RuntimeError(f"{_document_name(path)} is already open")
        backing = document.backing.renamed(path, target)
        async with document.sync:
            await self._lua("return _G.gigachad_rename(...)", old_path, path, str(backing.name))
            if backing.name != document.backing.name:
                document.backing.discard()  # Neovim refuses to `:w` a renamed buffer onto a name that exists
            document.backing = backing
            document.path = path
            del self._documents[old_path]
            self._documents[path] = document

    async def insert_lines(self, text: str) -> None:
        """Insert *text* as lines below the cursor of the shown document and move to the first."""
        await self._lua("return _G.gigachad_insert_lines(...)", text)

    async def insert_frame(self, text: str) -> None:
        """Insert the beamer frame *text* after the frame around the cursor and move there."""
        for _ in range(_INSERT_ATTEMPTS):
            state = await self._lua("return _G.gigachad_cursor_state()")
            frame = frame_insertion(state["lines"], state["row"], _buffer_lines(text))
            if await self._lua(
                "return _G.gigachad_insert_at(...)", frame.row, frame.lines, frame.cursor_row, state["buffer"], state["tick"]
            ):
                return
        raise RuntimeError("Neovim buffer kept changing, the slide was not inserted")

    async def insert_image(self, path: str, reference: str) -> None:
        """Put *path* in the cursor line's first `example-image` placeholder, else insert *reference* below the cursor."""
        for _ in range(_INSERT_ATTEMPTS):
            state = await self._lua("return _G.gigachad_cursor_state()")
            row, buffer, tick = state["row"], state["buffer"], state["tick"]
            filled = fill_placeholder(state["lines"][row - 1], path)
            if filled is None:
                inserted = await self._lua("return _G.gigachad_insert_at(...)", row, _buffer_lines(reference), row + 1, buffer, tick)
            else:
                inserted = await self._lua("return _G.gigachad_set_line(...)", row, filled, buffer, tick)
            if inserted:
                return
        raise RuntimeError("Neovim buffer kept changing, the image was not inserted")

    async def show_passage(self, path: str, passage: tuple[tuple[int, int], tuple[int, int]] | None) -> None:
        """Highlight *passage* of document *path* without moving the user's cursor, None clears it.

        Both ends are (row, byte column), 0-based.
        """
        first, last = passage or (None, None)
        await self._lua("return _G.gigachad_show_passage(...)", path, first and list(first), last and list(last))

    async def show_error(self, text: str) -> None:
        await self._lua("return _G.gigachad_show_error(...)", text)

    async def _base(self, path: str) -> str:
        document = self._documents.get(path)
        if document is None:
            raise RuntimeError(f"{_document_name(path)} is not open")
        return document.base

    async def _save(self, save: SaveDocument, path: str, text: str) -> dict[str, str | bool]:
        """Store *text* merged with the edits made elsewhere; `merged` tells whether those changed it."""
        document = self._documents.get(path)
        if document is None:
            raise RuntimeError(f"{_document_name(path)} is not open")
        base = document.base  # *text* grew from it, a `set_text` holding the lock may still move `base` on
        async with document.sync:
            theirs = await asyncio.to_thread(document.backing.disk_text)
            if theirs is None:
                theirs = document.base  # without a disk file, the newest text from elsewhere
            merged = text
            if theirs != base:
                try:
                    merged = await asyncio.to_thread(merge_theirs, base, text, theirs)
                except TextMergeError as exc:
                    raise TextMergeError(f"could not merge with the changed file, nothing written ({exc})") from exc
            stored = await save(document.path, merged, theirs)
            document.base = stored
            document.saves += 1
        return {"text": stored, "merged": merged != text}

    def _forget(self, path: str) -> None:
        if (document := self._documents.pop(path, None)) is not None:
            document.backing.discard()

    async def _buffer_state(self, path: str) -> dict[str, Any]:
        """The buffer's `text`, `modified` flag and change `tick`."""
        state = await self._lua("return _G.gigachad_buffer_state(...)", path)
        assert isinstance(state, dict)
        return state

    async def _lua(self, code: str, *args: object) -> object:
        await asyncio.wait_for(self._ready.wait(), _STARTUP_SECONDS * 2)  # a request that beat the save hook waits for it
        assert self._rpc is not None
        return await asyncio.wait_for(self._rpc.request("nvim_exec_lua", code, list(args)), _RPC_SECONDS)

    async def set_background(self, light: bool) -> None:
        """Set 'background' to light or dark, now or once connected."""
        self._background = "light" if light else "dark"
        if self._ready.is_set():
            await self._apply_background()

    async def _apply_background(self) -> None:
        assert self._rpc is not None
        await asyncio.wait_for(self._rpc.request("nvim_set_option_value", "background", self._background, {}), _RPC_SECONDS)

    async def read_output(self) -> bytes | None:
        """Next terminal output, None once the terminal has closed."""
        return await self._terminal.read_output()

    def write_input(self, data: bytes) -> None:
        self._terminal.write_input(data)

    def resize(self, rows: int, cols: int) -> None:
        self._terminal.resize(rows, cols)

    async def wait(self) -> int:
        """Wait for `nvim` to exit and return its exit code."""
        return await self._terminal.wait()

    async def close(self) -> None:
        """Stop `nvim` with what it started and delete the private copies, discarding unsaved edits."""
        if self._rpc is not None:
            await self._rpc.close()
        await self._terminal.close()
        shutil.rmtree(self._workdir, ignore_errors=True)
