"""Shell terminal sessions for logins with host access (`backend.identity.HOST_CAPABILITY`).

`WS /api/terminal/session` runs the user's login shell in the tab's working directory (the open message's `cwd`, the home
directory when it is absent or not a directory), one per connection. Binary frames carry
terminal bytes both ways, text frames carry JSON control messages:

With `"thread"` it attaches to the tmux session of that agent thread's running `terminal` processes instead, which
genai-host names (`lib.model_access.genai_host.running_terminal`). Only an existing session is attached to, none is ever created. When
the login does not own the thread, none of its processes runs or genai-host fails, the socket closes with a reason for the user.

- client -> server: `{"type": "open", "rows", "cols", "cwd"?, "thread"?}` first, then
  `{"type": "resize", "rows", "cols"}`,
  `{"type": "escape"}` (Esc pressed: the shell gets it while a program runs in the foreground, else the browser is told to leave)
  and `{"type": "processed", "bytes"}` (how many terminal bytes of this connection the page has processed so far). From the first
  one on, output waits while more than `_MAX_UNPROCESSED_BYTES` are on their way: xterm discards what overruns it. A page
  that never sends one, an older desktop app, is not held back
- server -> client: `{"type": "leave"}` for an Esc at the shell's prompt, `{"type": "exit", "code"}` when the shell exits

Leaving hangs up the shell's process group. Host code execution: the origin and host-access gate of `is_allowed_websocket`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from pathlib import Path
import pwd

from fastapi import APIRouter, Depends, WebSocket
from pydantic import BaseModel, Field, ValidationError
from starlette import status
from starlette.websockets import WebSocketState

from backend.identity import RequestIdentity, get_request_identity
from backend.routes.deps import get_thread_owners
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket
from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.host_programs.pty_process import PtyProcess
from lib.model_access import genai_host
from lib.threads.thread_owners import ThreadNotOwned

router = APIRouter(prefix="/api/terminal", tags=["terminal"])

log = logging.getLogger(__name__)

_MAX_UNPROCESSED_BYTES = 1024 * 1024


class OpenMessage(BaseModel):
    type: str = Field(pattern="^open$")
    rows: int = Field(gt=0, le=1000)
    cols: int = Field(gt=0, le=1000)
    cwd: str | None = None
    thread: str | None = None


class AttachRefused(Exception):
    """The thread's processes cannot be shown: the close code and the reason the user reads."""

    def __init__(self, code: int, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


async def attach_command(thread_id: str, identity: RequestIdentity) -> list[str]:
    """tmux attaching to the running processes of the login's thread *thread_id*, `AttachRefused` when there is nothing to show."""
    try:
        await asyncio.to_thread(get_thread_owners(identity).require, thread_id)
        terminal = await genai_host.running_terminal(thread_id)
    except ThreadNotOwned as exc:
        raise AttachRefused(POLICY_VIOLATION, "Thread not found") from exc
    except (UpstreamUnavailable, UpstreamContractError, UpstreamRequestFailed) as exc:
        log.warning("the running processes of thread %s are unknown: %s", thread_id, exc)
        raise AttachRefused(status.WS_1011_INTERNAL_ERROR, "Could not look up the agent's processes.") from exc
    if terminal is None:
        raise AttachRefused(status.WS_1000_NORMAL_CLOSURE, "The agent's processes have ended.")
    return ["tmux", "-S", terminal.socket_path, "attach-session", "-t", f"={terminal.session}"]


def login_shell() -> str:
    """`$SHELL`, else the shell of the backend's user account."""
    return os.environ.get("SHELL") or pwd.getpwuid(os.getuid()).pw_shell or "/bin/sh"


def start_directory(requested: str | None) -> Path:
    """`requested` when it is an existing directory, else the home directory."""
    if requested:
        path = Path(requested).expanduser()
        if path.is_absolute() and path.is_dir():
            return path
    return Path.home()


class _PageProgress:
    """How far the page is behind the output sent to it."""

    def __init__(self) -> None:
        self._sent_bytes = 0
        self._processed_bytes: int | None = None  # None until the page reports
        self._may_send = asyncio.Event()
        self._may_send.set()

    def add_sent(self, byte_count: int) -> None:
        self._sent_bytes += byte_count
        self._update()

    def set_processed(self, byte_count: int) -> None:
        self._processed_bytes = byte_count
        self._update()

    async def wait_until_caught_up(self) -> None:
        await self._may_send.wait()

    def _update(self) -> None:
        is_reporting = self._processed_bytes is not None
        if is_reporting and self._sent_bytes - self._processed_bytes > _MAX_UNPROCESSED_BYTES:
            self._may_send.clear()
        else:
            self._may_send.set()


async def _relay_output(websocket: WebSocket, shell: PtyProcess, page: _PageProgress) -> None:
    while (output := await shell.read_output()) is not None:
        await websocket.send_bytes(output)
        page.add_sent(len(output))
        await page.wait_until_caught_up()
    await websocket.send_json({"type": "exit", "code": await shell.wait()})


async def _relay_input(websocket: WebSocket, shell: PtyProcess, page: _PageProgress) -> None:
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return
        if message.get("bytes") is not None:
            shell.write_input(message["bytes"])
            continue
        control = json.loads(message.get("text") or "{}")
        if control.get("type") == "resize":
            shell.resize(int(control["rows"]), int(control["cols"]))
        elif control.get("type") == "processed":
            page.set_processed(int(control["bytes"]))
        elif control.get("type") == "escape":
            if shell.is_in_foreground():
                await websocket.send_json({"type": "leave"})
            else:
                shell.write_input(b"\x1b")


@router.websocket("/session")
async def terminal_session(websocket: WebSocket, identity: RequestIdentity = Depends(get_request_identity)) -> None:
    if not is_allowed_websocket(websocket, identity):
        await websocket.close(code=POLICY_VIOLATION)
        return
    await websocket.accept()
    try:
        opening = OpenMessage.model_validate(await websocket.receive_json())
    except (ValidationError, ValueError):
        await websocket.close(code=status.WS_1003_UNSUPPORTED_DATA)
        return
    try:
        argv = [login_shell(), "-l"] if opening.thread is None else await attach_command(opening.thread, identity)
    except AttachRefused as refused:
        await websocket.close(code=refused.code, reason=refused.reason)
        return
    shell = PtyProcess.spawn(argv, cwd=start_directory(opening.cwd), rows=opening.rows, cols=opening.cols)
    page = _PageProgress()
    relays = [asyncio.create_task(_relay_output(websocket, shell, page)), asyncio.create_task(_relay_input(websocket, shell, page))]
    try:
        await asyncio.wait(relays, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for relay in relays:
            relay.cancel()
        await asyncio.gather(*relays, return_exceptions=True)
        await shell.close()
        if websocket.client_state == WebSocketState.CONNECTED:
            with contextlib.suppress(RuntimeError):
                await websocket.close()
