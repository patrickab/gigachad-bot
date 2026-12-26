"""What the backend still has to do for a thread's workspace, as stored, and the locks its steps run under.

- Owns the columns `follow_up`, `worktree_request` and `review_rounds` of `thread_workspaces` (contract workspace-follow-ups):
  their types and every SQL statement on them. `lib.threads.thread_workspaces` owns the rows and the other columns
- Records and never decides: `lib.threads.thread_workspaces` decides what is asked for, held or landed,
  `lib.threads.workspace_follow_ups` which step comes next. Both call this module directly, and it imports neither
- At most one follow-up per workspace (a unique index), on the row of the thread that asked. A worktree request has a column
  of its own, so that it can wait beside the merge's follow-up
- Once-only across the production workers: a step moves by a conditional UPDATE, and only the one caller that gets True goes on
- `settle_with_ended_workspace` and `reset_review_rounds` run on the caller's connection, as part of the transaction that
  records the end of the thread's workspace or replaces it
- `follow_up_lock` tells a step at work from one whose worker died: whoever is in a claimed step holds it. In step
  `answering` that is the thread's continuation lock instead
  - The continuation lock keeps the thread in its folder, the folder lock keeps a workspace from being merged, released or
    synced. None is re-entrant
  - All locks a process holds share one pooled connection, taken off the event loop, however many steps are at work
- Apart from the locks, what is not `async` here blocks on the database: the event loop calls it through `asyncio.to_thread`
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import cache
import logging
from typing import TYPE_CHECKING, Literal

from psycopg import OperationalError
from psycopg.errors import UniqueViolation
from psycopg.sql import SQL, Identifier
from psycopg.types.json import Jsonb
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

MAX_FIX_ATTEMPTS = 2

# review: `starting` -> `reviewing` (until it ends) -> `telling` (its result is being handed to the agent)
# fix: `waiting` (for the asking thread's turn, if any, and until every session of the worktree is idle) -> `starting` (the
#   landing; back to `waiting` when the factory is busy) -> `landing` (until it ends) -> `asking` -> `waiting` again
# continue: `landed` (opening the fresh workspace, may be repeated) -> `telling` (the agent is being woken)
FollowUpStep = Literal["starting", "reviewing", "telling", "landing", "asking", "waiting", "answering", "landed"]
_LOCK_PREFIX = "workspace_follow_ups."
# Told apart from the thread's follow-up, whose lock takes the bare thread id.
_CONTINUATION_LOCK_SUFFIX = ".continuation"
_FOLDER_LOCK_PREFIX = "folder."
# Where a turn the backend wakes the agent for is stored: planned after a landing, or asked for by a reading agent.
WakeColumn = Literal["follow_up", "worktree_request"]
# How long a message waits while the thread moves back to the repository or into a fresh workspace.
CONTINUATION_WAIT_SECONDS = 10.0
_CONTINUATION_RETRY_SECONDS = 0.1


class FollowUpPending(Exception):
    """The workspace has a pending follow-up: no review or landing starts until it is done."""

    def __init__(self) -> None:
        super().__init__("This workspace is still busy with the last review or merge. Wait until that has finished.")


class PendingFollowUp(BaseModel):
    """A follow-up as stored: how far it got and the engine turn of the asking thread it waits for.

    - `turn`: None when it waits for no turn of that thread, as after a click on an idle one
    - `review`: `attempt` is its number since the user last had a say
    - `fix`: stored from the start of the merge on; `attempt` is None until a landing failed
    - `skips_gates`: its landings run no gates, the ones after a fix included
    - `is_merge_called_off`: the agent held the merge during the review, so none follows it by itself
    - `continue`: `attempt` counts the failed tries to wake the agent
    - `after_merge`: the agent's notes for the turn after the landing, empty when it left none; None: it is not woken
    - `new_worktree`: that turn goes on with the notes in a fresh worktree, instead of reporting from the main checkout
    """

    kind: Literal["review", "fix", "continue"]
    attempt: int | None
    step: FollowUpStep
    turn: str | None = None
    skips_gates: bool = False
    is_merge_called_off: bool = False
    after_merge: str | None = None
    new_worktree: bool = False

    @property
    def is_scheduled_merge(self) -> bool:
        """The first landing was not started yet; `starting` counts too, as a busy factory puts it back to `waiting`."""
        return self.kind == "fix" and self.step in ("waiting", "answering", "starting") and self.attempt is None

    @property
    def next_attempt(self) -> int | None:
        """The attempt a failed landing leads to; None once all are used up."""
        attempt = (self.attempt or 0) + 1
        return attempt if attempt <= MAX_FIX_ATTEMPTS else None


class WorktreeRequest(BaseModel):
    """The change a reading agent asked a worktree for; `attempt` counts the failed tries to wake it there."""

    task: str
    step: Literal["waiting", "telling"] = "waiting"
    attempt: int | None = None


@dataclass(frozen=True)
class RestingWorkspace:
    """An open workspace without a follow-up; `thread_ids` are all threads working in its folder, `opener` among them."""

    workspace_id: str
    opener: str
    thread_ids: list[str]
    repo: str
    target: str


def follow_up_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]:
    """Hold the thread's follow-up against every other caller, gone with this process; False when another holds it."""
    return _follow_up_locks(pool).hold(thread_id)


def continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]:
    """Keep the thread from being moved to another folder; never waits: False while it is being moved."""
    return follow_up_lock(pool, f"{thread_id}{_CONTINUATION_LOCK_SUFFIX}")


def awaited_continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]:
    """The same lock for moving the thread or taking its message back; waits as `_awaited_lock`."""
    return _awaited_lock(pool, f"{thread_id}{_CONTINUATION_LOCK_SUFFIX}")


def folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]:
    """Hold the workspace's folder for what the backend starts by itself (a landing, a conflict, parking).

    Never waits: False when another holds it.
    """
    return follow_up_lock(pool, f"{_FOLDER_LOCK_PREFIX}{workspace_id}")


def awaited_folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]:
    """The same lock for starting a turn in it or releasing it; waits as `_awaited_lock`."""
    return _awaited_lock(pool, f"{_FOLDER_LOCK_PREFIX}{workspace_id}")


@asynccontextmanager
async def _awaited_lock(pool: ConnectionPool, key: str) -> AsyncIterator[bool]:
    """Hold the lock *key*; False when another still holds it after `CONTINUATION_WAIT_SECONDS`."""
    deadline = asyncio.get_running_loop().time() + CONTINUATION_WAIT_SECONDS
    while True:
        async with follow_up_lock(pool, key) as is_locked:
            if is_locked or asyncio.get_running_loop().time() >= deadline:
                yield is_locked
                return
        await asyncio.sleep(_CONTINUATION_RETRY_SECONDS)


class _FollowUpLocks:
    """The follow-up locks this process holds: Postgres session locks on one pooled connection, returned once none is held.

    - A session may take a lock it already has again, so `_holders` keeps the callers within this process apart
    - One thread runs every acquire and release in order: a release also undoes an acquire whose caller was cancelled
    - A broken connection frees every lock: its replacement takes those of the `_holders` again
    """

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool
        self._connection: Connection | None = None
        self._holders: dict[str, object] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="follow-up-locks")

    @asynccontextmanager
    async def hold(self, thread_id: str) -> AsyncIterator[bool]:
        holder = object()
        try:
            yield await asyncio.wrap_future(self._executor.submit(self._acquire, thread_id, holder))
        finally:
            await asyncio.shield(asyncio.wrap_future(self._executor.submit(self._release, thread_id, holder)))

    def _acquire(self, thread_id: str, holder: object) -> bool:
        if thread_id in self._holders:
            return False
        try:
            is_locked = self._call_lock_function("pg_try_advisory_lock", thread_id)
            if is_locked:
                self._holders[thread_id] = holder
            return is_locked
        finally:
            self._return_unused_connection()

    def _release(self, thread_id: str, holder: object) -> None:
        if self._holders.get(thread_id) is not holder:
            return
        del self._holders[thread_id]
        try:
            self._call_lock_function("pg_advisory_unlock", thread_id)
        except OperationalError:
            log.warning("The connection of the follow-up locks broke, which freed them", exc_info=True)
        finally:
            self._return_unused_connection()

    def _call_lock_function(self, name: Literal["pg_try_advisory_lock", "pg_advisory_unlock"], thread_id: str) -> bool:
        connection = self._usable_connection()
        # Committed at once: the locks outlive the transaction, and the connection does not idle in one.
        with connection.transaction():
            query = f"SELECT {name}(hashtext(%s))"
            [(is_done,)] = connection.execute(query, (f"{_LOCK_PREFIX}{thread_id}",)).fetchall()
        return is_done

    def _usable_connection(self) -> Connection:
        if self._connection is not None and self._connection.closed:
            self._return_connection(self._connection)
        if self._connection is None:
            self._connection = self._pool.getconn()
            for thread_id in self._holders:
                self._call_lock_function("pg_try_advisory_lock", thread_id)
        return self._connection

    def _return_unused_connection(self) -> None:
        if self._connection is not None and not self._holders:
            self._return_connection(self._connection)

    def _return_connection(self, connection: Connection) -> None:
        self._connection = None
        self._pool.putconn(connection)


@cache
def _follow_up_locks(pool: ConnectionPool) -> _FollowUpLocks:
    return _FollowUpLocks(pool)


def pending_follow_ups(pool: ConnectionPool) -> dict[str, PendingFollowUp]:
    """Every pending follow-up by the thread that asked."""
    with pool.connection() as connection:
        rows = connection.execute("SELECT thread_id, follow_up FROM thread_workspaces WHERE follow_up IS NOT NULL").fetchall()
    return {thread_id: PendingFollowUp.model_validate(follow_up) for thread_id, follow_up in rows}


def due_worktree_requests(pool: ConnectionPool) -> dict[str, WorktreeRequest]:
    """By thread, every request with no follow-up of the thread and no starting or running merge of its workspace before it."""
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT thread_id, worktree_request FROM thread_workspaces asking"
            " WHERE worktree_request IS NOT NULL AND follow_up IS NULL AND NOT EXISTS ("
            "SELECT 1 FROM thread_workspaces merging WHERE merging.workspace_id = asking.workspace_id"
            " AND merging.follow_up->>'kind' = 'fix' AND merging.follow_up->>'step' IN ('starting', 'landing'))"
        ).fetchall()
    return {thread_id: WorktreeRequest.model_validate(request) for thread_id, request in rows}


def resting_workspaces(pool: ConnectionPool) -> list[RestingWorkspace]:
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT opener.workspace_id, opener.thread_id, array_agg(member.thread_id), opener.repo, opener.target"
            " FROM thread_workspaces opener JOIN thread_workspaces member USING (workspace_id)"
            " WHERE opener.is_opener AND opener.ended_state IS NULL"
            " AND NOT EXISTS (SELECT 1 FROM thread_spares spare WHERE spare.thread_id = opener.thread_id)"
            " GROUP BY opener.thread_id HAVING count(member.follow_up) = 0"
        ).fetchall()
    return [RestingWorkspace(*row) for row in rows]


def follow_up_of(pool: ConnectionPool, workspace_id: str) -> PendingFollowUp | None:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT follow_up FROM thread_workspaces WHERE workspace_id = %s AND follow_up IS NOT NULL", (workspace_id,)
        ).fetchone()
    return None if row is None else PendingFollowUp.model_validate(row[0])


def insert_follow_up(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Store the workspace's one follow-up; `FollowUpPending` when any of its threads already has one."""
    try:
        with pool.connection() as connection:
            cursor = connection.execute(
                "UPDATE thread_workspaces SET follow_up = %s"
                " WHERE thread_id = %s AND follow_up IS NULL",
                (Jsonb(follow_up.model_dump(mode="json")), thread_id),
            )
    except UniqueViolation as exc:
        raise FollowUpPending from exc
    if cursor.rowcount != 1:
        raise FollowUpPending


async def move_follow_up(
    pool: ConnectionPool,
    thread_id: str,
    from_step: FollowUpStep,
    to_step: FollowUpStep,
    *,
    turn: str | None = None,
    attempt: int | None = None,
) -> bool:
    """Move the thread's follow-up on; only the one caller that gets True goes on.

    *turn* (the one it now waits for) and *attempt* stay as stored when None.
    """
    changes: dict[str, str | int] = {"step": to_step}
    if turn is not None:
        changes["turn"] = turn
    if attempt is not None:
        changes["attempt"] = attempt
    return await asyncio.to_thread(_update_step, pool, "follow_up", thread_id, from_step, changes)


async def move_wake(
    pool: ConnectionPool, thread_id: str, column: WakeColumn, from_step: FollowUpStep, to_step: FollowUpStep, attempt: int
) -> bool:
    """`move_follow_up` for a wake of the agent, stored in *column*."""
    return await asyncio.to_thread(_update_step, pool, column, thread_id, from_step, {"step": to_step, "attempt": attempt})


def _update_step(
    pool: ConnectionPool,
    column: WakeColumn,
    thread_id: str,
    from_step: FollowUpStep,
    changes: dict[str, str | int],
) -> bool:
    with pool.connection() as connection:
        query = SQL("UPDATE thread_workspaces SET {0} = {0} || %s WHERE thread_id = %s AND {0}->>'step' = %s")
        cursor = connection.execute(query.format(Identifier(column)), (Jsonb(changes), thread_id, from_step))
    return cursor.rowcount == 1


def claim_landing(pool: ConnectionPool, thread_id: str, turn: str | None) -> bool:
    """Move a merge in `waiting` to `starting` if it still waits for *turn*, or still for none: a message may have changed that."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s WHERE thread_id = %s AND follow_up->>'step' = 'waiting'"
            " AND follow_up->>'turn' IS NOT DISTINCT FROM %s::text",
            (Jsonb({"step": "starting"}), thread_id, turn),
        )
    return cursor.rowcount == 1


def replace_told_review(pool: ConnectionPool, thread_id: str, merge: PendingFollowUp) -> bool:
    """Whether *merge* took the place of the review whose result was told; not when its merge was called off."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = %s WHERE thread_id = %s AND follow_up->>'kind' = 'review'"
            " AND follow_up->>'step' = 'telling' AND follow_up->>'is_merge_called_off' IS DISTINCT FROM 'true'",
            (Jsonb(merge.model_dump(mode="json")), thread_id),
        )
    return cursor.rowcount == 1


def pause_waiting_merge(pool: ConnectionPool, thread_id: str, review_limit: int) -> PendingFollowUp | None:
    """The thread's follow-up, a scheduled merge or next try paused; *review_limit* used-up reviews count from zero."""
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET review_rounds = 0 WHERE thread_id = %s AND follow_up IS NULL AND review_rounds >= %s",
            (thread_id, review_limit),
        )
        # A landing that starts right now is no longer in `waiting`.
        connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s WHERE thread_id = %s AND follow_up->>'step' = 'waiting'",
            (Jsonb({"step": "answering"}), thread_id),
        )
        row = connection.execute("SELECT follow_up FROM thread_workspaces WHERE thread_id = %s", (thread_id,)).fetchone()
    return None if row is None or row[0] is None else PendingFollowUp.model_validate(row[0])


async def resume_merge(pool: ConnectionPool, thread_id: str, turn: str | None) -> None:
    """Have a paused merge wait for *turn*, the one the message started; for the turn it waited for before when None."""
    await move_follow_up(pool, thread_id, "answering", "waiting", turn=turn)


def call_off_merge(pool: ConnectionPool, thread_id: str) -> bool:
    """Whether a merge that did not start yet was dropped, or the one after a review under way."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = NULL, review_rounds = 0 WHERE thread_id = %s"
            " AND follow_up->>'kind' = 'fix' AND follow_up->>'step' IN ('asking', 'waiting', 'answering')",
            (thread_id,),
        )
        review_cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s, review_rounds = 0 WHERE thread_id = %s"
            " AND follow_up->>'kind' = 'review' AND follow_up->>'is_merge_called_off' IS DISTINCT FROM 'true'",
            (Jsonb({"is_merge_called_off": True}), thread_id),
        )
    return cursor.rowcount + review_cursor.rowcount > 0


def reinstate_merge(pool: ConnectionPool, thread_id: str) -> bool:
    """Whether a called-off merge follows its review again; not once the result is being told, which says what follows."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s, review_rounds = (follow_up->>'attempt')::int"
            " WHERE thread_id = %s AND follow_up->>'kind' = 'review' AND follow_up->>'step' IN ('starting', 'reviewing')"
            " AND follow_up->>'is_merge_called_off' = 'true'",
            (Jsonb({"is_merge_called_off": False}), thread_id),
        )
    return cursor.rowcount == 1


async def end_follow_up(pool: ConnectionPool, thread_id: str) -> None:
    """Nothing is pending on the thread's workspace any more."""
    await asyncio.to_thread(_delete_follow_up, pool, thread_id)


def _delete_follow_up(pool: ConnectionPool, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET follow_up = NULL WHERE thread_id = %s", (thread_id,))


async def drop_planned_turn(pool: ConnectionPool, thread_id: str) -> bool:
    """The agent is not woken after the landing, e.g. as a message of the user starts that turn; whether it was to be."""
    return await asyncio.to_thread(_delete_planned_turn, pool, thread_id)


def _delete_planned_turn(pool: ConnectionPool, thread_id: str) -> bool:
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = NULL WHERE thread_id = %s AND follow_up->>'kind' = 'continue'", (thread_id,)
        )
    return cursor.rowcount == 1


def settle_with_ended_workspace(connection: Connection, workspace_id: str, *, is_landed: bool) -> None:
    """End the follow-up of a workspace that ended; after a landing, one whose agent is to be woken becomes that turn."""
    if is_landed:
        planned_turn = PendingFollowUp(kind="continue", attempt=None, step="landed").model_dump(
            mode="json", exclude={"after_merge", "new_worktree"}
        )
        connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s WHERE workspace_id = %s"
            " AND follow_up->>'kind' = 'fix' AND follow_up->>'after_merge' IS NOT NULL",
            (Jsonb(planned_turn), workspace_id),
        )
    connection.execute(
        "UPDATE thread_workspaces SET follow_up = NULL WHERE workspace_id = %s AND follow_up IS NOT NULL"
        " AND (%s OR follow_up->>'kind' <> 'continue')",
        (workspace_id, not is_landed),
    )


def worktree_request_of(pool: ConnectionPool, thread_id: str) -> WorktreeRequest | None:
    with pool.connection() as connection:
        row = connection.execute("SELECT worktree_request FROM thread_workspaces WHERE thread_id = %s", (thread_id,)).fetchone()
    return None if row is None or row[0] is None else WorktreeRequest.model_validate(row[0])


def store_worktree_request(pool: ConnectionPool, thread_id: str, request: WorktreeRequest) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET worktree_request = %s WHERE thread_id = %s", (Jsonb(request.model_dump()), thread_id)
        )


async def drop_worktree_request(pool: ConnectionPool, thread_id: str) -> bool:
    """The request is carried out or given up; whether there was one."""
    return await asyncio.to_thread(_delete_worktree_request, pool, thread_id)


def _delete_worktree_request(pool: ConnectionPool, thread_id: str) -> bool:
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET worktree_request = NULL WHERE thread_id = %s AND worktree_request IS NOT NULL",
            (thread_id,),
        )
    return cursor.rowcount == 1


async def drop_wake(pool: ConnectionPool, thread_id: str, column: WakeColumn) -> bool:
    """The agent is not woken any more; False when a message of the user took the wake's place."""
    drop = drop_planned_turn if column == "follow_up" else drop_worktree_request
    return await drop(pool, thread_id)


def review_rounds(pool: ConnectionPool, thread_id: str) -> int:
    with pool.connection() as connection:
        row = connection.execute("SELECT review_rounds FROM thread_workspaces WHERE thread_id = %s", (thread_id,)).fetchone()
    return 0 if row is None else row[0]


def store_review_rounds(pool: ConnectionPool, thread_id: str, rounds: int) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET review_rounds = %s WHERE thread_id = %s", (rounds, thread_id))


def reset_review_rounds(connection: Connection, thread_id: str) -> None:
    connection.execute("UPDATE thread_workspaces SET review_rounds = 0 WHERE thread_id = %s", (thread_id,))
