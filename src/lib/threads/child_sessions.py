"""Sessions an agent session starts to work for it, each an ordinary thread of the user in its own worktree.

- The parent ends its turn and is woken with a child's last answer once the child stopped, those that stop together in one message
- Only a message of the parent makes it wait for the child: what the user writes to the child wakes nobody
- An archived parent is not woken: it is told once the user unarchives it
- A child the user deleted, or whose task the user removed, still wakes its parent
- Several backend processes run this: what counts or wakes the children of a parent holds that parent's lock
- A child cannot start children, and a parent waits for `MAX_WORKING_CHILDREN` at most
- A child stopped by a usage limit (`limit_resumes`) or whose subagents work goes on by itself, so the parent keeps waiting for it
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import groupby
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from lib.foundation.background import FailureLog, repeat
from lib.foundation.git import main_checkout
from lib.foundation.upstream import ContractModel
from lib.threads import (
    engine,
    limit_resumes,
    own_threads,
    spare_threads,
    thread_owners,
    thread_sends,
    thread_workspaces,
    user_threads,
    workspace_follow_up_store,
)
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import ThreadOwners
from lib.threads.thread_secrets import ThreadSecrets

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from uuid import UUID

    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

MAX_WORKING_CHILDREN = 4
POLL_SECONDS = 5
MAX_ANSWER_CHARS = 16_000
# By then `limit_resumes` has noted a child that a usage limit stopped, or found that none did
FAILURE_SETTLES_AFTER = limit_resumes.QUOTA_SETTLES_AFTER + timedelta(seconds=2 * limit_resumes.POLL_SECONDS)
# Several children started together wait for each other's worktrees
START_WAIT_SECONDS = 120.0

_failures = FailureLog(log, "Session %s was not told the results of its child sessions yet: %s")
_child_failures = FailureLog(log, "The result of child session %s could not be read yet: %s")


class ChildRefused(Exception):
    """The session cannot start or message this child."""


class ChildSession(ContractModel):
    thread_id: str
    title: str
    status: engine.ThreadStatus
    # Whether the parent will be woken with its result
    is_awaited: bool


@dataclass(frozen=True)
class _Child:
    thread_id: str
    parent_thread_id: str
    title: str
    awaited_turn_id: str | None
    is_deleted: bool


@dataclass(frozen=True)
class _Result:
    child: _Child
    status: engine.TurnStatus | Literal["deleted by the user"]
    text: str


async def start(pool: ConnectionPool, parent_thread_id: str, title: str, task: str, model: str | None) -> str:
    """Start a child on *task* and return its thread id; without a *model* it takes the parent's."""
    async with _held_children(pool, parent_thread_id):
        if await asyncio.to_thread(_child, pool, parent_thread_id) is not None:
            raise ChildRefused("This session is a child session itself and cannot start further ones: do the work here.")
        await _require_room(pool, parent_thread_id)
        parent = await engine.get_thread(parent_thread_id)
        user_id = await asyncio.to_thread(thread_owners.owner_of, pool, parent_thread_id)
        folder = await asyncio.to_thread(main_checkout, Path(parent.cwd)) or Path(parent.cwd)
        await _require_worktrees(folder)
        child = await spare_threads.start_thread(
            pool,
            user_id,
            folder,
            role=engine.CODING_ROLE,
            model=parent.model if model is None else parent.model.model_copy(update={"model": model}),
            agent=None,
            title=title,
            branch=None,
        )
        try:
            await asyncio.to_thread(_store, pool, child.thread_id, parent_thread_id, title)
            turn_id = await thread_sends.send(pool, child.thread_id, await _briefing(pool, parent, task))
            await asyncio.to_thread(_await_turn, pool, child.thread_id, turn_id)
        except Exception:
            await _discard(pool, user_id, child.thread_id)
            raise
    return child.thread_id


async def message(pool: ConnectionPool, parent_thread_id: str, thread_id: str, text: str) -> None:
    """Send *text* to the child, after its running turn, and wait for its next result."""
    async with _held_children(pool, parent_thread_id):
        child = await asyncio.to_thread(_child, pool, thread_id)
        if child is None or child.is_deleted or child.parent_thread_id != parent_thread_id:
            raise ChildRefused(f"{thread_id} is no child session of this one: list_child_sessions names them.")
        if (await engine.get_thread(thread_id)).archived:
            raise ChildRefused("The user archived this child session: start a new one or do the work here.")
        if child.awaited_turn_id is None:
            await _require_room(pool, parent_thread_id)
        elif await _has_untold_result(pool, child):
            raise ChildRefused("This child has just stopped: end your turn, you are woken with its result. Message it after that.")
        turn_id = await thread_sends.send(pool, thread_id, text, mode="followUp")
        await asyncio.to_thread(_await_turn, pool, thread_id, turn_id)


async def listed(pool: ConnectionPool, parent_thread_id: str) -> list[ChildSession]:
    children = {child.thread_id: child for child in await asyncio.to_thread(_children, pool, parent_thread_id)}
    threads = await user_threads.with_open_secrets(await engine.list_threads(children), ThreadSecrets(pool))
    return [
        ChildSession(
            thread_id=thread.thread_id,
            title=children[thread.thread_id].title,
            status=thread.status,
            is_awaited=children[thread.thread_id].awaited_turn_id is not None,
        )
        for thread in threads
    ]


@asynccontextmanager
async def _held_children(pool: ConnectionPool, parent_thread_id: str) -> AsyncIterator[None]:
    """Keep every other call and the wakes from the parent's children."""
    key = _lock_key(parent_thread_id)
    async with workspace_follow_up_store.awaited_follow_up_lock(pool, key, START_WAIT_SECONDS) as is_locked:
        if not is_locked:
            raise ChildRefused("Other child sessions of this session are still being started: try again.")
        yield


def _lock_key(parent_thread_id: str) -> str:
    return f"child-sessions.{parent_thread_id}"


async def _require_worktrees(folder: Path) -> None:
    targets = await thread_workspaces.workspace_targets(folder)
    if targets is None or targets.current is None or targets.no_worktree is not None:
        raise ChildRefused("This folder gives sessions no worktree of their own, so children would share its files: do the work here.")


async def _discard(pool: ConnectionPool, user_id: UUID, thread_id: str) -> None:
    """Delete the child that never got its task."""
    try:
        await user_threads.delete(pool, ThreadOwners(pool, user_id), ThreadImports(pool), thread_id)
    except Exception:
        log.exception("The child session %s got no task and could not be deleted", thread_id)


async def _require_room(pool: ConnectionPool, parent_thread_id: str) -> None:
    children = await asyncio.to_thread(_children, pool, parent_thread_id)
    if sum(child.awaited_turn_id is not None for child in children) >= MAX_WORKING_CHILDREN:
        raise ChildRefused(f"{MAX_WORKING_CHILDREN} child sessions work already: end your turn, you are woken once one stops.")


async def _briefing(pool: ConnectionPool, parent: engine.ThreadSummary, task: str) -> str:
    workspace = await thread_workspaces.reconciled_workspace_of(pool, parent.thread_id)
    parent_name = f'The session "{parent.title}"' if parent.title else "Another session"
    lines = [
        f"{parent_name} started you for this task and is woken with your last message once you stop: end with your result, or "
        "with what you need to go on.",
        "Commit your work to your branch and leave the merge to that session.",
    ]
    if workspace is not None and not workspace.is_ended:
        lines.append(f"It works on branch `{workspace.branch}`: run `git merge {workspace.branch}` first to start from its commits.")
    return f"{task}\n\n({' '.join(lines)})"


async def tick(pool: ConnectionPool) -> None:
    """Wake every parent whose awaited children stopped or were deleted."""
    await asyncio.to_thread(_forget_deleted, pool)
    children = await asyncio.to_thread(_children, pool)
    awaited = [child for child in children if child.awaited_turn_id and not own_threads.is_foreign_thread(child.parent_thread_id)]
    resuming_ids = await _resuming_thread_ids(pool) if awaited else set()
    asked_ids = {thread_id for child in awaited for thread_id in (child.thread_id, child.parent_thread_id)}
    threads = {thread.thread_id: thread for thread in await engine.list_threads(asked_ids)}
    archived_ids = {thread_id for thread_id, thread in threads.items() if thread.archived}
    stopped = [
        child
        for child in awaited
        if child.parent_thread_id not in archived_ids
        and (child.is_deleted or (child.thread_id not in resuming_ids and _has_stopped(threads.get(child.thread_id))))
    ]
    for parent_thread_id, siblings in groupby(stopped, key=lambda child: child.parent_thread_id):
        try:
            await _tell_results(pool, parent_thread_id, list(siblings))
        except Exception as exc:
            _failures.failed(parent_thread_id, str(exc))
        else:
            _failures.succeeded(parent_thread_id)


async def _tell_results(pool: ConnectionPool, parent_thread_id: str, stopped: list[_Child]) -> None:
    async with workspace_follow_up_store.follow_up_lock(pool, _lock_key(parent_thread_id)) as is_locked:
        if not is_locked:
            return
        # Another process may have told them, or the parent sent a new message, since they were read
        current = set(await asyncio.to_thread(_children, pool, parent_thread_id))
        results = [result for child in stopped if child in current and (result := await _result_or_none(child))]
        if results:
            await _wake(pool, parent_thread_id, results)


async def _has_untold_result(pool: ConnectionPool, child: _Child) -> bool:
    """Whether the awaited child stopped and its parent is about to be woken with the result."""
    if child.thread_id in await _resuming_thread_ids(pool):
        return False
    return _has_stopped(await engine.get_thread(child.thread_id)) and await _result(child) is not None


async def _resuming_thread_ids(pool: ConnectionPool) -> set[str]:
    """The threads that go on by themselves although no turn runs: once there is quota again, or their subagents ended."""
    return set(await asyncio.to_thread(limit_resumes.waiting_thread_ids, pool)) | await engine.threads_with_subagents()


def _has_stopped(thread: engine.ThreadSummary | None) -> bool:
    if thread is None:
        return False
    is_fresh_failure = datetime.now(UTC) - datetime.fromisoformat(thread.updated_at) < FAILURE_SETTLES_AFTER
    return thread.status == "idle" or (thread.status == "failed" and not is_fresh_failure)


async def _result_or_none(child: _Child) -> _Result | None:
    """The child's `_result`; one that cannot be read does not hold back those of its siblings."""
    try:
        result = await _result(child)
    except Exception as exc:
        _child_failures.failed(child.thread_id, str(exc))
        return None
    _child_failures.succeeded(child.thread_id)
    return result


async def _result(child: _Child) -> _Result | None:
    """How the child's work since the awaited turn ended, None while it goes on."""
    if child.is_deleted:
        return _Result(child, "deleted by the user", "(the session is gone)")
    items = await engine.items(child.thread_id)
    start = next((index for index, item in enumerate(items) if item["turn"] == child.awaited_turn_id), None)
    if start is None:
        try:
            if await engine.turn_outcome(child.thread_id, child.awaited_turn_id or "") is None:
                return None
        except engine.ThreadNotFound:
            return _Result(child, "interrupted", "(the user removed your message from the session)")
    # The user may have gone on with the child: its latest turn tells the result, not the awaited one
    outcome = await engine.turn_outcome(child.thread_id, await engine.latest_turn(child.thread_id))
    if outcome is None:
        return None
    answers = [str(item["text"]) for item in items[start:] if item["type"] == "assistant" and str(item["text"]).strip()]
    text = answers[-1] if answers else "(no answer)"
    if len(text) > MAX_ANSWER_CHARS:
        text = f"{text[:MAX_ANSWER_CHARS]}\n(cut: ask the session for the rest)"
    if outcome.status == "failed":
        text = f"{text}\nError: {outcome.message}"
    return _Result(child, outcome.status, text)


async def _wake(pool: ConnectionPool, parent_thread_id: str, results: list[_Result]) -> None:
    texts = [await _told(pool, result) for result in results]
    summary = ", ".join(f"{result.child.title}: {result.status}" for result in results)
    # Told before it is noted: after a crash in between, a result told twice beats a lost one
    await spare_threads.inject(pool, parent_thread_id, "\n\n".join(texts), f"Child session {summary}")
    for result in results:
        await asyncio.to_thread(_settle, pool, result.child)


async def _told(pool: ConnectionPool, result: _Result) -> str:
    child = result.child
    workspace = None if child.is_deleted else await thread_workspaces.reconciled_workspace_of(pool, child.thread_id)
    branch = f", work on branch `{workspace.branch}`" if workspace is not None else ""
    return f'Child session "{child.title}" ({child.thread_id}) {result.status}{branch}. Its last message:\n{result.text}'


_IS_DELETED = "NOT EXISTS (SELECT FROM agent_threads WHERE agent_threads.thread_id = child_sessions.thread_id)"
_COLUMNS = f"thread_id, parent_thread_id, title, awaited_turn_id, {_IS_DELETED}"


def _children(pool: ConnectionPool, parent_thread_id: str | None = None) -> list[_Child]:
    """The children of the parent, or of all, siblings beside each other."""
    with pool.connection() as connection:
        rows = connection.execute(
            f"SELECT {_COLUMNS} FROM child_sessions WHERE %(parent)s::text IS NULL OR parent_thread_id = %(parent)s"
            " ORDER BY parent_thread_id, created_at",
            {"parent": parent_thread_id},
        ).fetchall()
    return [_Child(*row) for row in rows]


def _child(pool: ConnectionPool, thread_id: str) -> _Child | None:
    with pool.connection() as connection:
        row = connection.execute(f"SELECT {_COLUMNS} FROM child_sessions WHERE thread_id = %s", (thread_id,)).fetchone()
    return None if row is None else _Child(*row)


def _store(pool: ConnectionPool, thread_id: str, parent_thread_id: str, title: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO child_sessions (thread_id, parent_thread_id, title) VALUES (%s, %s, %s)", (thread_id, parent_thread_id, title)
        )


def _forget_deleted(pool: ConnectionPool) -> None:
    """Drop the deleted children no parent waits for."""
    with pool.connection() as connection:
        connection.execute(f"DELETE FROM child_sessions WHERE awaited_turn_id IS NULL AND {_IS_DELETED}")


def _await_turn(pool: ConnectionPool, thread_id: str, turn_id: str) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE child_sessions SET awaited_turn_id = %s WHERE thread_id = %s", (turn_id, thread_id))


def _settle(pool: ConnectionPool, child: _Child) -> None:
    """Nothing when the parent sent the child another message meanwhile: it waits for that one's result."""
    with pool.connection() as connection:
        connection.execute(
            "UPDATE child_sessions SET awaited_turn_id = NULL WHERE thread_id = %s AND awaited_turn_id = %s",
            (child.thread_id, child.awaited_turn_id),
        )


async def run_forever(pool: ConnectionPool) -> None:
    await repeat(lambda: tick(pool), POLL_SECONDS, "The child sessions could not be checked")
