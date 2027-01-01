"""Background upkeep of the previews: ends the idle ones and drops those of workspaces, tasks and reviews that are over.

While disk space is short, stopped live previews lose the databases they kept. A sweep that cannot learn from the factory
what still exists drops nothing. The app slots get their upkeep here too.
"""

import asyncio
import logging
import time
from uuid import UUID

from lib.factory_client import factory_cli, factory_workspaces
from lib.factory_client.generated_models import ListedTasks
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
from lib.previews.workspace_preview import KEY_PREFIX, give_up_oldest_copy, stop_idle
from lib.storage.database_copy import RESERVE_BYTES, free_disk_bytes

log = logging.getLogger(__name__)

SWEEP_SECONDS = 600
APP_SLOTS_SECONDS = 60
# Far beyond a look at a task's preview, and beyond a review that waits out its rate limits.
PREVIEW_MAX_AGE_SECONDS = 12 * 60 * 60


async def sweep() -> int:
    """Drop the previews nothing needs any more; the number dropped. One that fails is left for the next sweep."""
    # Collected before the factory is asked: what is made in between is never taken for ended.
    workspace_ids = await asyncio.to_thread(_previewed_workspace_ids)
    task_ids = await asyncio.to_thread(_previewed_task_ids)
    review_keys = await asyncio.to_thread(_previewed_review_keys)
    if not (workspace_ids or task_ids or review_keys):
        return 0
    open_workspaces = await factory_workspaces.list_workspaces()
    # With `all`: every task there is, not only the unfinished and recent ones.
    listed_tasks = factory_cli.validated(ListedTasks, await factory_cli.factory_call("tasks.list", {"all": True}))
    # Through `UUID`, which refuses a shortened id: it would match no candidate, and an open workspace would look ended.
    ended_workspace_ids = workspace_ids - {str(UUID(workspace.id)) for workspace in open_workspaces}
    removed_task_ids = task_ids - {str(UUID(task.id)) for task in listed_tasks.tasks}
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
    try:
        await sweep()
    finally:  # also when the factory does not answer, but after the ended workspaces gave their space back
        await asyncio.to_thread(_give_up_copies_while_space_is_short)


def _give_up_copies_while_space_is_short() -> None:
    count = 0
    while free_disk_bytes() < RESERVE_BYTES and give_up_oldest_copy():
        count += 1
    if count:
        log.info("Gave up the kept databases of %d stopped live previews: disk space is short", count)


async def clean_up_forever() -> None:
    await background.repeat(_stop_idle_and_sweep, SWEEP_SECONDS, "Preview cleanup failed")


async def _maintain_app_slots() -> None:
    if done := await asyncio.to_thread(app_slots.maintain):
        log.info("App slots: %s", done)


async def maintain_app_slots_forever() -> None:
    await background.repeat(_maintain_app_slots, APP_SLOTS_SECONDS, "App slot upkeep failed")
