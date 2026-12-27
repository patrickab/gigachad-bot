"""Live file change reports for signed-in logins: `WS /api/files/watch`.

Text frames carry JSON, the watch lives as long as the socket:

- client -> server: `{"type": "watch", "files": [<absolute path>...], "folders": [<absolute path>...],
  "checkouts": [<absolute path>...]}` replaces the whole
  watch set of this socket. A folder reports the files below it that changed, not LaTeX build output, `.git` or `node_modules`.
  A path new in the set is reported once it is watched, changed or not, a folder by its own path. So is one that stays when
  the folders around it changed in a way that another watch takes it over.
  A checkout is a folder of a git repository, watched by `lib.host_files.checkout_watch`; one outside a repository is never
  reported.
  Frames that are not a watch message are ignored
- server -> client: `{"type": "changed", "path"}` for a created, modified, moved-in or deleted watched file (a deleted file
  is reported too, the client reads it again and handles the 404),
  `{"type": "refused", "path", "message"}` for a path the file roots refuse to read or that has no folder to watch in, the
  rest of the set is watched anyway. For a checkout:
  - `{"type": "checkout_changed", "path"}` when its git state changes and once when it is watched
  - `{"type": "checkout_saved", "path"}` when the state is the same but a file that counts as changed was saved again
  - `{"type": "checkout_unwatched", "path"}` once when it has too many folders to be watched, no frame of it follows
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from typing import Literal, NamedTuple

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from backend.routes.deps import get_file_roots
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket
from lib.host_files.checkout_watch import CheckoutReport, CheckoutWatcher
from lib.host_files.file_roots import FileRoots
from lib.host_files.file_watch import FileWatcher

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/files", tags=["files"])


class WatchMessage(BaseModel):
    type: Literal["watch"]
    files: list[str] = []
    folders: list[str] = []
    checkouts: list[str] = []


def _refusal(roots: FileRoots, path: Path, *, folder: bool) -> str | None:
    """Why the file roots or the disk do not allow watching *path*, None when they do."""
    if not path.is_absolute():
        return "Path is not absolute"
    if not roots.contains(path):
        return "Path outside file roots"
    if not (path if folder else path.parent).is_dir():
        return "Not a folder" if folder else "Folder does not exist"
    return None


class _Admitted(NamedTuple):
    """The paths of a watch message that may be watched, and a `refused` frame per path that may not."""

    files: list[Path]
    folders: list[Path]
    checkouts: list[Path]
    refusals: list[dict[str, str]]


def _admit(roots: FileRoots, message: WatchMessage) -> _Admitted:
    refusals: list[dict[str, str]] = []

    def admitted(paths: list[str], *, folder: bool) -> list[Path]:
        reasons = {path: _refusal(roots, Path(path), folder=folder) for path in paths}
        refusals.extend({"type": "refused", "path": path, "message": reason} for path, reason in reasons.items() if reason)
        return [Path(path) for path, reason in reasons.items() if not reason]

    files = admitted(message.files, folder=False)
    folders = admitted(message.folders, folder=True)
    return _Admitted(files, folders, admitted(message.checkouts, folder=True), refusals)


async def _serve(websocket: WebSocket, roots: FileRoots, watcher: FileWatcher, checkout_watcher: CheckoutWatcher) -> None:
    while True:
        try:
            message = WatchMessage.model_validate(await websocket.receive_json())
        except (ValidationError, ValueError):
            log.warning("Ignoring a frame that is not a watch message")
            continue
        # The roots may list git worktrees, which runs git: off the event loop.
        admitted = await asyncio.to_thread(_admit, roots, message)
        for refusal in admitted.refusals:
            await websocket.send_json(refusal)
        watcher.replace(admitted.files, admitted.folders)
        checkout_watcher.replace(admitted.checkouts)


@router.websocket("/watch")
async def watch_files(websocket: WebSocket, roots: FileRoots = Depends(get_file_roots)) -> None:
    """Refuse untrusted origins like `/api/neovim/session`, the login is the one `get_file_roots` requires."""
    if not is_allowed_websocket(websocket):
        await websocket.close(code=POLICY_VIOLATION)
        return
    await websocket.accept()

    async def report(path: str) -> None:
        await websocket.send_json({"type": "changed", "path": path})

    async def report_checkout(path: str, report: CheckoutReport) -> None:
        await websocket.send_json({"type": f"checkout_{report}", "path": path})

    watcher = FileWatcher(report)
    checkout_watcher = CheckoutWatcher(report_checkout)
    try:
        with contextlib.suppress(WebSocketDisconnect):
            await _serve(websocket, roots, watcher, checkout_watcher)
    finally:
        await asyncio.gather(watcher.close(), checkout_watcher.close())
