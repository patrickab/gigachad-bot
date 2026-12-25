"""Previews nobody uses end by themselves: a background sweep stops the idle live ones (`workspace_preview.stop_idle`)
and drops those of ended workspaces, of tasks that no longer exist and the overaged ones of tasks and reviews.

- Live candidates are the full UUIDs among the `live-<id>` state directories and the `gigachad_preview_live-<id>`
  databases of `preview_server_url()`; test suites use other ids on the same server
- Task candidates are the state directories named by a full UUID, review candidates the `review-<wave id>` ones
- A task or review preview is overaged `PREVIEW_MAX_AGE_SECONDS` after its start, whether or not anyone looks at it:
  a task's was left without Stop, a review's by a killed runner. Only a start writes directly into a state directory,
  so its modification time is the start's, also when no state was written yet
- Candidates are collected before the factory is asked: a workspace or task made in between is never taken for an ended one
- Only the factory's `workspaces.list` and `tasks.list` say what exists. A sweep whose listing or answer fails raises
  before any drop, also of an overaged preview
- `lib.factory_preview.stop_preview` ends a preview that has a state; what no state names (a database, a directory
  without a readable `state.json`) is removed after it, under the same lock
- The app slots of `lib.app_slots` get their upkeep here too, more often: `APP_SLOTS_SECONDS`
- Provides `start()`/`stop()` for the backend lifespan: both now and every `SWEEP_SECONDS`, in every backend
  worker; two sweeps at once are harmless, as a workspace never reopens and drops take turns under the lock
"""

import asyncio
import contextlib
import logging
import shutil
import time
from uuid import UUID

import psycopg
from pydantic import BaseModel

from lib import app_slots, factory_cli
from lib.factory_preview import (
    DATABASE_CONNECT_TIMEOUT_SECONDS,
    REVIEW_KEY_PREFIX,
    _admin,
    _preview_lock,
    _readable_state,
    _state_root,
    _task_directory,
    preview_server_url,
    stop_preview,
)
from lib.workspace_preview import KEY_PREFIX, stop_idle

log = logging.getLogger(__name__)

SWEEP_SECONDS = 600
APP_SLOTS_SECONDS = 60
# Far beyond a look at a task's preview, and beyond a review that waits out its rate limits: the factory sets it no limit.
PREVIEW_MAX_AGE_SECONDS = 12 * 60 * 60
DATABASE_PREFIX = f"gigachad_preview_{KEY_PREFIX}"


class ListedEntry(BaseModel):
    """An entry of `workspaces.list` or `tasks.list`, of which only the id matters here."""

    id: UUID


class OpenWorkspaces(BaseModel):
    """The factory's `workspaces.list` answer; ended workspaces are left out of it."""

    workspaces: list[ListedEntry]


class ListedTasks(BaseModel):
    """The factory's `tasks.list` answer with `all`: every task there is, not only the unfinished and recent ones."""

    tasks: list[ListedEntry]


async def sweep() -> int:
    """Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep."""
    workspace_ids = await asyncio.to_thread(_previewed_workspace_ids)
    task_ids = await asyncio.to_thread(_previewed_task_ids)
    review_keys = await asyncio.to_thread(_previewed_review_keys)
    if not (workspace_ids or task_ids or review_keys):
        return 0
    open_workspaces = OpenWorkspaces.model_validate(await factory_cli.factory_call("workspaces.list", {}))
    listed_tasks = ListedTasks.model_validate(await factory_cli.factory_call("tasks.list", {"all": True}))
    ended_workspace_ids = workspace_ids - _ids(open_workspaces.workspaces)
    removed_task_ids = task_ids - _ids(listed_tasks.tasks)
    # Aged only now: a preview started again while the factory answered is young.
    overaged_keys = {key for key in task_ids | review_keys if _is_overaged(key)}

    database_of_key = {f"{KEY_PREFIX}{workspace_id}": f"{DATABASE_PREFIX}{workspace_id}" for workspace_id in ended_workspace_ids}
    database_of_key |= {key: f"gigachad_preview_{key}" for key in removed_task_ids | overaged_keys}
    dropped_count = 0
    for key, database in sorted(database_of_key.items()):
        try:
            await asyncio.to_thread(_drop_preview, key, database)
            dropped_count += 1
        except Exception:
            log.exception("The unused preview %s could not be dropped", key)
    return dropped_count


def _ids(entries: list[ListedEntry]) -> set[str]:
    return {str(entry.id) for entry in entries}


def _previewed_workspace_ids() -> set[str]:
    """The workspaces that have a live preview's state directory or database."""
    database_ids = {name.removeprefix(DATABASE_PREFIX) for name in _preview_databases()}
    return _directory_ids(KEY_PREFIX) | {workspace_id for workspace_id in database_ids if _is_full_uuid(workspace_id)}


def _previewed_task_ids() -> set[str]:
    """The tasks that have a preview's state directory, which is made before the database and removed after it."""
    return _directory_ids(prefix="")


def _previewed_review_keys() -> set[str]:
    """The state keys of the review previews that have a state directory."""
    return {f"{REVIEW_KEY_PREFIX}{wave_id}" for wave_id in _directory_ids(REVIEW_KEY_PREFIX)}


def _is_overaged(key: str) -> bool:
    """Whether the preview under state key *key* started more than `PREVIEW_MAX_AGE_SECONDS` ago."""
    try:
        started_at = _task_directory(key).stat().st_mtime
    except FileNotFoundError:  # stopped since it was listed
        return False
    return time.time() - started_at > PREVIEW_MAX_AGE_SECONDS


def _directory_ids(prefix: str) -> set[str]:
    """The full UUIDs that follow *prefix* in the names of the state directories."""
    root = _state_root()
    names = [entry.name for entry in root.iterdir()] if root.is_dir() else []
    ids = {name.removeprefix(prefix) for name in names if name.startswith(prefix)}
    return {preview_id for preview_id in ids if _is_full_uuid(preview_id)}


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


def _drop_preview(key: str, database: str) -> None:
    """Stop the preview under state key *key*, then remove its *database* and directory where no state named them."""
    with contextlib.suppress(ValueError):  # an undecodable or unparsable state names no process to end: removed below
        stop_preview(key)
    with _preview_lock(key):
        was_started_again = _readable_state(key) is not None
        if was_started_again:  # by a start that waited for the lock: only its state knows the processes to end
            return
        _admin(database, "dropped", "DROP DATABASE IF EXISTS {} WITH (FORCE)")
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
                log.info("Dropped %d unused previews", count)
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
