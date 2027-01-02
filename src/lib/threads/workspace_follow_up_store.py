"""Stores what the backend still has to do for a thread's workspace, and holds the locks its steps run under."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import cache
import logging
from typing import TYPE_CHECKING, Annotated, Literal

from psycopg import OperationalError
from psycopg.errors import UniqueViolation
from psycopg.sql import SQL, Identifier
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field, TypeAdapter

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

MAX_FIX_ATTEMPTS = 2

ReviewStep = Literal["starting", "reviewing", "telling"]
MergeStep = Literal["waiting", "answering", "starting", "landing", "asking"]
WakeStep = Literal["landed", "telling"]
FollowUpStep = Literal[ReviewStep, MergeStep, WakeStep]
_UNDER_WAY_MERGE_STEPS: tuple[MergeStep, ...] = ("starting", "landing")
_LOCK_PREFIX = "workspace_follow_ups."
_CONTINUATION_LOCK_SUFFIX = ".continuation"
_FOLDER_LOCK_PREFIX = "folder."
WakeColumn = Literal["follow_up", "worktree_request"]
CONTINUATION_WAIT_SECONDS = 10.0
_CONTINUATION_RETRY_SECONDS = 0.1


class FollowUpPending(Exception):
    """The workspace has a pending follow-up: no review or landing starts until it is done."""

    def __init__(self) -> None:
        super().__init__("This workspace is still busy with the last review or merge. Wait until that has finished.")


class _FollowUp(BaseModel):
    wake_notes: str | None = None  # None: the agent is not woken after the landing
    wakes_in_new_worktree: bool = False


class PendingReview(_FollowUp):
    kind: Literal["review"] = "review"
    request_id: str = ""  # empty in rows stored before it existed
    review_number: int  # counts from 1 again once the user had a say
    step: ReviewStep = "starting"
    is_merge_called_off: bool = False


class PendingMerge(_FollowUp):
    """A merge until it landed or was given up, the agent's fixes of failed landings included."""

    kind: Literal["fix"] = "fix"
    fix_attempt: int | None = None  # None: no landing failed yet
    step: MergeStep = "waiting"
    turn: str | None = None  # the asking thread's turn that has to complete first
    skips_gates: bool = False

    @property
    def is_under_way(self) -> bool:
        return self.step in _UNDER_WAY_MERGE_STEPS

    @property
    def awaits_first_landing(self) -> bool:
        # A busy factory puts `starting` back to `waiting`.
        return self.step in ("waiting", "answering", "starting") and self.fix_attempt is None

    @property
    def next_fix_attempt(self) -> int | None:
        """None once all are used up."""
        attempt = (self.fix_attempt or 0) + 1
        return attempt if attempt <= MAX_FIX_ATTEMPTS else None


class PendingWake(_FollowUp):
    """The turn the agent is woken for after its merge landed."""

    kind: Literal["continue"] = "continue"
    used_tries: int | None = None
    step: WakeStep = "landed"


PendingFollowUp = PendingReview | PendingMerge | PendingWake
_FOLLOW_UP: TypeAdapter[PendingFollowUp] = TypeAdapter(Annotated[PendingFollowUp, Field(discriminator="kind")])


class WorktreeRequest(BaseModel):
    """The change a reading agent asked a worktree for."""

    task: str
    step: Literal["waiting", "telling"] = "waiting"
    used_tries: int | None = None


@dataclass(frozen=True)
class RestingWorkspace:
    """An open workspace without a follow-up."""

    workspace_id: str
    opener: str
    thread_ids: list[str]  # with the opener's
    repo: str
    target: str


def follow_up_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]:
    """Hold the thread's follow-up until the end of the block or this process; False at once when another holds it."""
    return _follow_up_locks(pool).hold(thread_id)


def continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]:
    """Keep the thread from being moved to another folder; False at once while it is being moved."""
    return follow_up_lock(pool, f"{thread_id}{_CONTINUATION_LOCK_SUFFIX}")


def awaited_continuation_lock(pool: ConnectionPool, thread_id: str) -> AbstractAsyncContextManager[bool]:
    """The `continuation_lock`; False only when another still holds it after `CONTINUATION_WAIT_SECONDS`."""
    return awaited_follow_up_lock(pool, f"{thread_id}{_CONTINUATION_LOCK_SUFFIX}")


def folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]:
    """Keep turns from starting in the workspace and it from being merged, released or synced; False at once when held."""
    return follow_up_lock(pool, f"{_FOLDER_LOCK_PREFIX}{workspace_id}")


def awaited_folder_lock(pool: ConnectionPool, workspace_id: str) -> AbstractAsyncContextManager[bool]:
    """The `folder_lock`; False only when another still holds it after `CONTINUATION_WAIT_SECONDS`."""
    return awaited_follow_up_lock(pool, f"{_FOLDER_LOCK_PREFIX}{workspace_id}")


@asynccontextmanager
async def awaited_follow_up_lock(
    pool: ConnectionPool, key: str, wait_seconds: float = CONTINUATION_WAIT_SECONDS
) -> AsyncIterator[bool]:
    """The `follow_up_lock`; False only when another still holds it after *wait_seconds*."""
    deadline = asyncio.get_running_loop().time() + wait_seconds
    while True:
        async with follow_up_lock(pool, key) as is_locked:
            if is_locked or asyncio.get_running_loop().time() >= deadline:
                yield is_locked
                return
        await asyncio.sleep(_CONTINUATION_RETRY_SECONDS)


class _FollowUpLocks:
    """The locks this process holds, all on one pooled connection; not re-entrant."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool
        self._connection: Connection | None = None
        # Postgres grants a session a lock it already has, so the callers within this process are kept apart here.
        self._holders: dict[str, object] = {}
        # One worker keeps the order: a release also undoes an acquire whose caller was cancelled.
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
            # A broken connection freed every lock.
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
    """By the thread that asked."""
    with pool.connection() as connection:
        rows = connection.execute("SELECT thread_id, follow_up FROM thread_workspaces WHERE follow_up IS NOT NULL").fetchall()
    return {thread_id: _FOLLOW_UP.validate_python(follow_up) for thread_id, follow_up in rows}


def due_worktree_requests(pool: ConnectionPool) -> dict[str, WorktreeRequest]:
    """By thread; a request is due once the thread has no follow-up and no merge of its workspace starts or runs."""
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT thread_id, worktree_request FROM thread_workspaces asking"
            " WHERE worktree_request IS NOT NULL AND follow_up IS NULL AND NOT EXISTS ("
            "SELECT 1 FROM thread_workspaces merging WHERE merging.workspace_id = asking.workspace_id"
            " AND merging.follow_up->>'kind' = 'fix' AND merging.follow_up->>'step' = ANY(%s))",
            (list(_UNDER_WAY_MERGE_STEPS),),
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
    return None if row is None else _FOLLOW_UP.validate_python(row[0])


def insert_follow_up(pool: ConnectionPool, thread_id: str, follow_up: PendingFollowUp) -> None:
    """Store the workspace's one follow-up; `FollowUpPending` when any of its threads already has one.

    A merge takes over the plan a failed one left, which also stays stored in case this one does not start.
    """
    takes_over_plan = isinstance(follow_up, PendingMerge)
    try:
        with pool.connection() as connection:
            cursor = connection.execute(
                "UPDATE thread_workspaces SET told_stuck_step = NULL,"
                " follow_up = %s || CASE WHEN %s THEN coalesce(failed_merge_plan, '{}') ELSE '{}' END"
                " WHERE thread_id = %s AND follow_up IS NULL",
                (Jsonb(follow_up.model_dump()), takes_over_plan, thread_id),
            )
    except UniqueViolation as exc:
        raise FollowUpPending from exc
    if cursor.rowcount != 1:
        raise FollowUpPending


def is_stuck_step_told(pool: ConnectionPool, thread_id: str, pending: PendingFollowUp | WorktreeRequest) -> bool:
    """Whether any worker told the user that *pending* keeps failing."""
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT 1 FROM thread_workspaces WHERE thread_id = %s AND told_stuck_step = %s",
            (thread_id, Jsonb(pending.model_dump())),
        ).fetchone()
    return row is not None


def store_stuck_step_told(pool: ConnectionPool, thread_id: str, pending: PendingFollowUp | WorktreeRequest) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET told_stuck_step = %s WHERE thread_id = %s", (Jsonb(pending.model_dump()), thread_id)
        )


def clear_stuck_step_told(pool: ConnectionPool, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET told_stuck_step = NULL WHERE thread_id = %s AND told_stuck_step IS NOT NULL",
            (thread_id,),
        )


async def move_follow_up(
    pool: ConnectionPool,
    thread_id: str,
    from_step: FollowUpStep,
    to_step: FollowUpStep,
    *,
    turn: str | None = None,
    fix_attempt: int | None = None,
) -> bool:
    """Whether this caller moved the follow-up on: of several, one gets True and does the step.

    *turn* and *fix_attempt* stay as stored when None.
    """
    changes: dict[str, str | int] = {"step": to_step}
    if turn is not None:
        changes["turn"] = turn
    if fix_attempt is not None:
        changes["fix_attempt"] = fix_attempt
    return await asyncio.to_thread(_update_step, pool, "follow_up", thread_id, from_step, changes)


async def move_wake(
    pool: ConnectionPool, thread_id: str, column: WakeColumn, from_step: FollowUpStep, to_step: FollowUpStep, used_tries: int
) -> bool:
    """`move_follow_up` for a wake of the agent."""
    changes: dict[str, str | int] = {"step": to_step, "used_tries": used_tries}
    return await asyncio.to_thread(_update_step, pool, column, thread_id, from_step, changes)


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
    """Whether the waiting merge was moved to `starting`; not when a message had it wait for another turn than *turn*."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s WHERE thread_id = %s AND follow_up->>'step' = 'waiting'"
            " AND follow_up->>'turn' IS NOT DISTINCT FROM %s::text",
            (Jsonb({"step": "starting"}), thread_id, turn),
        )
    return cursor.rowcount == 1


def replace_told_review(pool: ConnectionPool, thread_id: str, merge: PendingMerge) -> bool:
    """Whether *merge* took the place of the review whose result was told; not when it was called off."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = %s WHERE thread_id = %s AND follow_up->>'kind' = 'review'"
            " AND follow_up->>'step' = 'telling' AND follow_up->>'is_merge_called_off' IS DISTINCT FROM 'true'",
            (Jsonb(merge.model_dump()), thread_id),
        )
    return cursor.rowcount == 1


def pause_waiting_merge(pool: ConnectionPool, thread_id: str, review_limit: int) -> PendingFollowUp | None:
    """Pause a waiting merge and answer the thread's follow-up. With none, *review_limit* used-up reviews count from zero."""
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
    return None if row is None or row[0] is None else _FOLLOW_UP.validate_python(row[0])


async def resume_merge(pool: ConnectionPool, thread_id: str, turn: str | None) -> None:
    """Have a paused merge wait for *turn*; None: for the turn it waited for before."""
    await move_follow_up(pool, thread_id, "answering", "waiting", turn=turn)


def call_off_merge(pool: ConnectionPool, thread_id: str) -> bool:
    """Whether a merge was called off: one that did not start yet, or the one to follow a review."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = NULL, failed_merge_plan = NULL, review_rounds = 0 WHERE thread_id = %s"
            " AND follow_up->>'kind' = 'fix' AND follow_up->>'step' <> ALL(%s)",
            (thread_id, list(_UNDER_WAY_MERGE_STEPS)),
        )
        review_cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s, review_rounds = 0 WHERE thread_id = %s"
            " AND follow_up->>'kind' = 'review' AND follow_up->>'is_merge_called_off' IS DISTINCT FROM 'true'",
            (Jsonb({"is_merge_called_off": True}), thread_id),
        )
    return cursor.rowcount + review_cursor.rowcount > 0


def reinstate_merge(pool: ConnectionPool, thread_id: str) -> bool:
    """Whether a called-off merge follows its review again; not once the review's result is being told."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = follow_up || %s, review_rounds = (follow_up->>'review_number')::int"
            " WHERE thread_id = %s AND follow_up->>'kind' = 'review' AND follow_up->>'step' IN ('starting', 'reviewing')"
            " AND follow_up->>'is_merge_called_off' = 'true'",
            (Jsonb({"is_merge_called_off": False}), thread_id),
        )
    return cursor.rowcount == 1


async def end_follow_up(pool: ConnectionPool, thread_id: str) -> None:
    await asyncio.to_thread(_delete_follow_up, pool, thread_id)


def _delete_follow_up(pool: ConnectionPool, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET follow_up = NULL WHERE thread_id = %s", (thread_id,))


async def end_failed_merge(pool: ConnectionPool, thread_id: str) -> None:
    """End the thread's merge and keep the turn planned for after it for the next one."""
    await asyncio.to_thread(_delete_failed_merge, pool, thread_id)


def _delete_failed_merge(pool: ConnectionPool, thread_id: str) -> None:
    merge_only_fields = list(PendingMerge.model_fields.keys() - _FollowUp.model_fields.keys())
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET follow_up = NULL, failed_merge_plan ="
            " CASE WHEN follow_up->>'wake_notes' IS NOT NULL THEN follow_up - %s::text[] END"
            " WHERE thread_id = %s AND follow_up->>'kind' = 'fix'",
            (merge_only_fields, thread_id),
        )


async def drop_failed_merge_plan(pool: ConnectionPool, thread_id: str) -> None:
    await asyncio.to_thread(_delete_failed_merge_plan, pool, thread_id)


def _delete_failed_merge_plan(pool: ConnectionPool, thread_id: str) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE thread_workspaces SET failed_merge_plan = NULL WHERE thread_id = %s", (thread_id,))


async def drop_planned_turn(pool: ConnectionPool, thread_id: str) -> bool:
    """Whether the agent was still to be woken after the landing, which it no longer is."""
    return await asyncio.to_thread(_delete_planned_turn, pool, thread_id)


def _delete_planned_turn(pool: ConnectionPool, thread_id: str) -> bool:
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET follow_up = NULL WHERE thread_id = %s AND follow_up->>'kind' = 'continue'", (thread_id,)
        )
    return cursor.rowcount == 1


def settle_with_ended_workspace(connection: Connection, workspace_id: str, *, is_landed: bool) -> None:
    """End the workspace's follow-up and failed merges' plans; a landed merge that wakes its agent becomes a `PendingWake`."""
    if is_landed:
        merge_only_fields = list(PendingMerge.model_fields.keys() - PendingWake.model_fields.keys())
        wake = PendingWake().model_dump(exclude=set(_FollowUp.model_fields))
        connection.execute(
            "UPDATE thread_workspaces SET follow_up = (follow_up - %s::text[]) || %s WHERE workspace_id = %s"
            " AND follow_up->>'kind' = 'fix' AND follow_up->>'wake_notes' IS NOT NULL",
            (merge_only_fields, Jsonb(wake), workspace_id),
        )
    connection.execute(
        "UPDATE thread_workspaces SET follow_up = NULL WHERE workspace_id = %s AND follow_up IS NOT NULL"
        " AND (%s OR follow_up->>'kind' <> 'continue')",
        (workspace_id, not is_landed),
    )
    connection.execute(
        "UPDATE thread_workspaces SET failed_merge_plan = NULL WHERE workspace_id = %s AND failed_merge_plan IS NOT NULL",
        (workspace_id,),
    )


def worktree_request_of(pool: ConnectionPool, thread_id: str) -> WorktreeRequest | None:
    with pool.connection() as connection:
        row = connection.execute("SELECT worktree_request FROM thread_workspaces WHERE thread_id = %s", (thread_id,)).fetchone()
    return None if row is None or row[0] is None else WorktreeRequest.model_validate(row[0])


def store_worktree_request(pool: ConnectionPool, thread_id: str, request: WorktreeRequest) -> None:
    stored = Jsonb(request.model_dump())
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_workspaces SET worktree_request = %s, told_stuck_step = NULL WHERE thread_id = %s", (stored, thread_id)
        )


async def drop_worktree_request(pool: ConnectionPool, thread_id: str) -> bool:
    """Whether there was a request to drop."""
    return await asyncio.to_thread(_delete_worktree_request, pool, thread_id)


def _delete_worktree_request(pool: ConnectionPool, thread_id: str) -> bool:
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_workspaces SET worktree_request = NULL WHERE thread_id = %s AND worktree_request IS NOT NULL",
            (thread_id,),
        )
    return cursor.rowcount == 1


async def drop_wake(pool: ConnectionPool, thread_id: str, column: WakeColumn) -> bool:
    """Whether there was a wake to drop; False when a message of the user took its place."""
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
