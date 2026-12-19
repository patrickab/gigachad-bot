"""Shell terminal sessions for logins with host access (`backend.identity.HOST_CAPABILITY`).

`WS /api/terminal/session` runs the user's login shell in the tab's working directory (the open message's `cwd`, the home
directory when it is absent or not a directory), one per connection. Binary frames carry
terminal bytes both ways, text frames carry JSON control messages:

`"agents"` views `cwd`'s repo's agent processes (`agent-proc`, `~/.local/bin`) instead: `"running"` attaches its tmux
session (agent-proc's naming: the git top-level folder's name, holding only the running `agent-*` windows) as a grouped
session that closes with the connection, `"finished"` runs `agent-proc browse`, a picker over the logs of finished runs.

- client -> server: `{"type": "open", "rows", "cols", "cwd"?, "agents"?: "running"|"finished"}` first, then `{"type": "resize", "rows", "cols"}` and
  `{"type": "escape"}` (Esc pressed: the shell gets it while a program runs in the foreground, else the browser is told to leave)
- server -> client: `{"type": "leave"}` for an Esc at the shell's prompt, `{"type": "exit", "code"}` when the shell exits

Leaving hangs up the shell's process group. Host code execution: the origin and host-access gate of `is_allowed_websocket`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from pathlib import Path
from typing import Literal
import pwd
import subprocess

from fastapi import APIRouter, Depends, WebSocket
from pydantic import BaseModel, Field, ValidationError
from starlette import status
from starlette.websockets import WebSocketState

from backend.identity import RequestIdentity, get_request_identity
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket
from lib.pty_process import PtyProcess

router = APIRouter(prefix="/api/terminal", tags=["terminal"])


class OpenMessage(BaseModel):
    type: str = Field(pattern="^open$")
    rows: int = Field(gt=0, le=1000)
    cols: int = Field(gt=0, le=1000)
    cwd: str | None = None
    agents: Literal["running", "finished"] | None = None


def agent_session_command(directory: Path) -> list[str]:
    """tmux attaching a throwaway session grouped with `directory`'s agent-proc session (its windows are the running processes)."""
    toplevel = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=directory, capture_output=True, text=True)
    session = Path(toplevel.stdout.strip() if toplevel.returncode == 0 else directory).name
    return ["tmux", "new-session", "-t", f"={session}:", ";", "set-option", "destroy-unattached", "on"]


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


async def _relay_output(websocket: WebSocket, shell: PtyProcess) -> None:
    while (output := await shell.read_output()) is not None:
        await websocket.send_bytes(output)
    await websocket.send_json({"type": "exit", "code": await shell.wait()})


async def _relay_input(websocket: WebSocket, shell: PtyProcess) -> None:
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
    directory = start_directory(opening.cwd)
    if opening.agents == "running":
        argv = await asyncio.to_thread(agent_session_command, directory)
    elif opening.agents == "finished":
        argv = [login_shell(), "-lc", "agent-proc browse"]
    else:
        argv = [login_shell(), "-l"]
    shell = PtyProcess.spawn(argv, cwd=directory, rows=opening.rows, cols=opening.cols)
    relays = [asyncio.create_task(_relay_output(websocket, shell)), asyncio.create_task(_relay_input(websocket, shell))]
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
