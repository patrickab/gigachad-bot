"""Background upkeep of the previews: ends the idle ones and drops those of workspaces, tasks and reviews that are over.

A sweep that cannot learn from the factory what still exists drops nothing. The app slots get their upkeep here too.
"""

import asyncio
import logging
import time
from uuid import UUID

from pydantic import BaseModel

from lib.factory_client import factory_cli, factory_workspaces
from lib.foundation import background
from lib.previews import app_slots
from lib.previews.preview_runtime import (
    REVIEW_KEY_PREFIX,
    database_keys,
    preview_directory,
    preview_lock,
    read_state_if_readable,
    remove_remains,
    state_root,
    stop_preview,
)
from lib.previews.workspace_preview import KEY_PREFIX, stop_idle

log = logging.getLogger(__name__)

SWEEP_SECONDS = 600
APP_SLOTS_SECONDS = 60
# Far beyond a look at a task's preview, and beyond a review that waits out its rate limits.
PREVIEW_MAX_AGE_SECONDS = 12 * 60 * 60


class ListedTask(BaseModel):
    id: UUID


class ListedTasks(BaseModel):
    """The factory's `tasks.list` answer."""

    tasks: list[ListedTask]


async def sweep() -> int:
    """Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep."""
    # Collected before the factory is asked: what is made in between is never taken for ended.
    workspace_ids = await asyncio.to_thread(_previewed_workspace_ids)
    task_ids = await asyncio.to_thread(_previewed_task_ids)
    review_keys = await asyncio.to_thread(_previewed_review_keys)
    if not (workspace_ids or task_ids or review_keys):
        return 0
    open_workspaces = await factory_workspaces.list_workspaces()
    listed_tasks = ListedTasks.model_validate(await factory_cli.factory_call("tasks.list", {"all": True}))
    # Through `UUID`, which refuses a shortened id: it would match no candidate, and an open workspace would look ended.
    ended_workspace_ids = workspace_ids - {str(UUID(workspace.id)) for workspace in open_workspaces}
    removed_task_ids = task_ids - {str(task.id) for task in listed_tasks.tasks}
    # Aged only now: a preview started again while the factory answered is young.
    overaged_keys = {key for key in task_ids | review_keys if _is_overaged(key)}

    ended_workspace_keys = {f"{KEY_PREFIX}{workspace_id}" for workspace_id in ended_workspace_ids}
    dropped_count = 0
    for key in sorted(ended_workspace_keys | removed_task_ids | overaged_keys):
        try:
            await asyncio.to_thread(_drop_preview, key)
            dropped_count += 1
        except Exception:
            log.exception("The unused preview %s could not be dropped", key)
    if dropped_count:
        log.info("Dropped %d unused previews", dropped_count)
    return dropped_count


def _previewed_workspace_ids() -> set[str]:
    # Only full UUIDs: test suites use other ids on the same server.
    database_ids = {key.removeprefix(KEY_PREFIX) for key in database_keys(KEY_PREFIX)}
    return _directory_ids(KEY_PREFIX) | {workspace_id for workspace_id in database_ids if _is_full_uuid(workspace_id)}


def _previewed_task_ids() -> set[str]:
    return _directory_ids(prefix="")


def _previewed_review_keys() -> set[str]:
    return {f"{REVIEW_KEY_PREFIX}{wave_id}" for wave_id in _directory_ids(REVIEW_KEY_PREFIX)}


def _is_overaged(key: str) -> bool:
    try:  # only a start writes directly into the directory, so this is its time, also before a state was written
        started_at = preview_directory(key).stat().st_mtime
    except FileNotFoundError:  # stopped since it was listed
        return False
    return time.time() - started_at > PREVIEW_MAX_AGE_SECONDS


def _directory_ids(prefix: str) -> set[str]:
    """The full UUIDs that follow *prefix* in the names of the state directories."""
    root = state_root()
    names = [entry.name for entry in root.iterdir()] if root.is_dir() else []
    ids = {name.removeprefix(prefix) for name in names if name.startswith(prefix)}
    return {preview_id for preview_id in ids if _is_full_uuid(preview_id)}


def _is_full_uuid(text: str) -> bool:
    """Whether *text* is a UUID as the factory writes it, with dashes and no braces."""
    try:
        return str(UUID(text)) == text
    except ValueError:
        return False


def _drop_preview(key: str) -> None:
    """Stop the preview under state key *key* and remove also a database or directory that has no state."""
    stop_preview(key)
    with preview_lock(key):
        was_started_again = read_state_if_readable(key) is not None  # by a start that waited for the lock
        if not was_started_again:
            remove_remains(key)


async def _stop_idle_and_sweep() -> None:
    try:
        if count := await asyncio.to_thread(stop_idle):
            log.info("Stopped %d idle live previews", count)
    except Exception:
        log.exception("Stopping idle previews failed")
    await sweep()


async def clean_up_forever() -> None:
    await background.repeat(_stop_idle_and_sweep, SWEEP_SECONDS, "Preview cleanup failed")


async def _maintain_app_slots() -> None:
    if done := await asyncio.to_thread(app_slots.maintain):
        log.info("App slots: %s", done)


async def maintain_app_slots_forever() -> None:
    await background.repeat(_maintain_app_slots, APP_SLOTS_SECONDS, "App slot upkeep failed")
