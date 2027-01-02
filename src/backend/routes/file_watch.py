"""`WS /api/files/watch`: reports live which files, folders and git checkouts changed on disk.

The client sends `WatchMessage` frames, each replacing the socket's whole watch set. The server answers with JSON frames:

- `{"type": "changed", "path"}`: a file of the set or in one of its folders was written or deleted. Every path of the set
  is also reported once when its watch starts
- `{"type": "refused", "path", "message"}`: this path is not watched, the rest of the set is
- `{"type": "checkout_<report>", "path"}`: a `CheckoutReport` about a checkout
- `{"type": "ping"}`: the regular heartbeat
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from typing import Literal, NamedTuple

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ValidationError

from backend.http_plumbing import heartbeat
from backend.routes.deps import get_file_roots
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket
from lib.host_files.checkout_watch import CheckoutReport, CheckoutWatcher
from lib.host_files.file_roots import FileRoots
from lib.host_files.file_watch import FileWatcher

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/files", tags=["files"])


class WatchMessage(BaseModel):
    """Absolute paths to watch from now on. *checkouts* are folders in git repositories."""

    type: Literal["watch"]
    files: list[str] = []
    folders: list[str] = []
    checkouts: list[str] = []


def _refusal(roots: FileRoots, path: Path, *, folder: bool) -> str | None:
    """Why *path* cannot be watched, None when it can."""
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
        # Off the event loop: the check can run git
        admitted = await asyncio.to_thread(_admit, roots, message)
        for refusal in admitted.refusals:
            await websocket.send_json(refusal)
        watcher.replace(admitted.files, admitted.folders)
        checkout_watcher.replace(admitted.checkouts)


@router.websocket("/watch")
async def watch_files(websocket: WebSocket, roots: FileRoots = Depends(get_file_roots)) -> None:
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
            async with heartbeat(websocket):
                await _serve(websocket, roots, watcher, checkout_watcher)
    finally:
        await asyncio.gather(watcher.close(), checkout_watcher.close())
