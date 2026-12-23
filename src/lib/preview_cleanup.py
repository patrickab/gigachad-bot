"""Live previews nobody uses end without anyone opening their thread: a background sweep stops the idle ones
(`workspace_preview.stop_idle`) and forgets those of ended workspaces.

- Candidates are the full UUIDs among the `live-<id>` state directories and the `gigachad_preview_live-<id>` databases
  of `preview_server_url()`; test suites use other ids on the same server
- Candidates are collected before the factory is asked: a workspace opened in between is never taken for an ended one
- Only the factory's `workspaces.list` says what is open. A sweep whose listing or answer fails raises before any drop
- `lib.workspace_preview.forget` ends a preview that has a state; what no state names (a database, a directory without
  a readable `state.json`) is removed after it, under the same lock
- The app slots of `lib.app_slots` get their upkeep here too, more often: `APP_SLOTS_SECONDS`
- Provides `start()`/`stop()` for the backend lifespan: both now and every `SWEEP_SECONDS`, in every backend
  worker; two sweeps at once are harmless, as a workspace never reopens and drops take turns under the lock
"""

import asyncio
import contextlib
import logging
import shutil
from uuid import UUID

import psycopg
from pydantic import BaseModel

from lib import app_slots, factory_cli
from lib.factory_preview import (
    DATABASE_CONNECT_TIMEOUT_SECONDS,
    _admin,
    _locked,
    _readable_state,
    _state_root,
    _task_directory,
    preview_server_url,
)
from lib.workspace_preview import KEY_PREFIX, forget, stop_idle

log = logging.getLogger(__name__)

SWEEP_SECONDS = 600
APP_SLOTS_SECONDS = 60
DATABASE_PREFIX = f"gigachad_preview_{KEY_PREFIX}"


class OpenWorkspace(BaseModel):
    """An entry of `workspaces.list`, of which only the id matters here."""

    id: UUID


class OpenWorkspaces(BaseModel):
    """The factory's `workspaces.list` answer; ended workspaces are left out of it."""

    workspaces: list[OpenWorkspace]


async def sweep() -> int:
    """Drop the live previews of ended workspaces; the number dropped. One that fails is left for the next sweep."""
    previewed_ids = await asyncio.to_thread(_previewed_workspace_ids)
    if not previewed_ids:
        return 0
    answer = OpenWorkspaces.model_validate(await factory_cli.factory_call("workspaces.list", {}))
    open_ids = {str(workspace.id) for workspace in answer.workspaces}
    dropped_count = 0
    for workspace_id in sorted(previewed_ids - open_ids):
        try:
            await asyncio.to_thread(_drop_preview, workspace_id)
            dropped_count += 1
        except Exception:
            log.exception("The preview of the ended workspace %s could not be dropped", workspace_id)
    return dropped_count


def _previewed_workspace_ids() -> set[str]:
    """The workspaces that have a live preview's state directory or database."""
    root = _state_root()
    directory_names = [entry.name for entry in root.iterdir()] if root.is_dir() else []
    directory_ids = {name.removeprefix(KEY_PREFIX) for name in directory_names if name.startswith(KEY_PREFIX)}
    database_ids = {name.removeprefix(DATABASE_PREFIX) for name in _preview_databases()}
    return {workspace_id for workspace_id in directory_ids | database_ids if _is_full_uuid(workspace_id)}


def _preview_databases() -> list[str]:
    with psycopg.connect(preview_server_url(), connect_timeout=DATABASE_CONNECT_TIMEOUT_SECONDS) as connection:
        rows = connection.execute("SELECT datname FROM pg_database WHERE starts_with(datname, %s)", (DATABASE_PREFIX,))
        return [name for (name,) in rows]


def _is_full_uuid(text: str) -> bool:
    """Whether *text* is a UUID as the factory writes it; `UUID` alone also reads it without dashes or in braces."""
    try:
        return str(UUID(text)) == text
    except ValueError:
        return False


def _drop_preview(workspace_id: str) -> None:
    """Forget the workspace's preview, then remove its database and directory where no state named them."""
    with contextlib.suppress(ValueError):  # an undecodable or unparsable state names no process to end: removed below
        forget(workspace_id)
    key = f"{KEY_PREFIX}{workspace_id}"
    with _locked():
        was_selected_again = _readable_state(key) is not None
        if was_selected_again:  # by a selection that waited for the lock: only its state knows the processes to end
            return
        _admin(f"{DATABASE_PREFIX}{workspace_id}", "dropped", "DROP DATABASE IF EXISTS {} WITH (FORCE)")
        shutil.rmtree(_task_directory(key), ignore_errors=True)


async def _sweep_forever() -> None:
    while True:
        try:
            if count := await asyncio.to_thread(stop_idle):
                log.info("Stopped %d idle live previews", count)
        except Exception:
            log.exception("Stopping idle previews failed")
        try:
            if count := await sweep():
                log.info("Dropped the live previews of %d ended workspaces", count)
        except Exception:
            log.exception("Preview cleanup failed")
        await asyncio.sleep(SWEEP_SECONDS)


async def _maintain_app_slots_forever() -> None:
    while True:
        try:
            if done := await asyncio.to_thread(app_slots.maintain):
                log.info("App slots: %s", done)
        except Exception:
            log.exception("App slot upkeep failed")
        await asyncio.sleep(APP_SLOTS_SECONDS)


_tasks: list[asyncio.Task[None]] = []


def start() -> None:
    """Stop idle previews and sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime."""
    _tasks.append(asyncio.create_task(_sweep_forever(), name="preview-cleanup"))
    _tasks.append(asyncio.create_task(_maintain_app_slots_forever(), name="app-slot-upkeep"))


async def stop() -> None:
    for task in _tasks:
        task.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)
    _tasks.clear()
