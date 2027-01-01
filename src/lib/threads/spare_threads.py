"""Threads prepared ahead of use: a new thread takes one over instead of waiting for its worktree and its agent's process.

One hidden spare is kept for each of the places used last and given up when a user's thread needs its room. A preview
neither keeps nor claims any, since its database may name another backend's spares.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import timedelta
import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg
from psycopg.types.json import Jsonb

from config import is_preview
from lib.factory_client import factory_workspaces
from lib.factory_client.factory_cli import FactoryCallError, FactoryCliMissing
from lib.foundation import perf
from lib.foundation.git import git_ok
from lib.foundation.machine_settings import machine_settings
from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed, UpstreamUnavailable
from lib.previews.preview_runtime import NoFreePreviewPort, PreviewError
from lib.threads import engine, thread_workspaces, user_threads
from lib.threads.thread_configs import AgentRef, Deviations, ThreadConfig, ThreadConfigs
from lib.threads.thread_imports import ThreadImports
from lib.threads.thread_owners import SparePlace, ThreadOwners
from lib.threads.workspace_follow_up_store import follow_up_lock

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from uuid import UUID

    from psycopg_pool import ConnectionPool

    from lib.threads.thread_workspaces import ThreadWorkspace, TurnPlace, TurnStarter

log = logging.getLogger(__name__)

KEPT_FOR = timedelta(hours=24)
# A spare unready for longer was being prepared or claimed by a worker that died.
ABANDONED_AFTER = timedelta(minutes=5)
UPKEEP_SECONDS = 60
# Another worker's round may have read the places before the one that was just used.
UPKEEP_RETRY_SECONDS = 1
PREPARATION_WAIT_SECONDS = 10
PREPARATION_POLL_SECONDS = 0.2
SLOTS_PER_SPARE = 10
INSTRUCTION_FILES = ("AGENTS.md", "CLAUDE.md")
_NO_ROOM = (factory_workspaces.FactoryBusy, NoFreePreviewPort)

_UPKEEP_LOCK = "spare-threads"
_FAILURES = (
    engine.EngineRejected, engine.ThreadNotFound, UpstreamRequestFailed, UpstreamContractError, UpstreamUnavailable,
    FactoryCallError, FactoryCliMissing, PreviewError, thread_workspaces.WorkspaceEnded, thread_workspaces.SessionsAtWork,
)

_upkeep_due = asyncio.Event()
# The event loop holds only weak references to its tasks
_process_starts: set[asyncio.Task[None]] = set()


@dataclass(frozen=True)
class StartPlace:
    """What a new thread is asked for; '' stands for no branch or agent. The model may differ from its spare's."""

    user_id: UUID
    cwd: str
    branch: str
    role: str
    agent: str
    model: engine.ModelRef | None

    @property
    def key(self) -> tuple[UUID, str, str, str, str]:
        return (self.user_id, self.cwd, self.branch, self.role, self.agent)

    def is_served_by(self, model: engine.ModelRef | None) -> bool:
        """Whether a spare on *model* can become this thread: a pinned model can change, the harness cannot."""
        if self.model is None or model is None:
            return self.model is model
        return self.model.harness == model.harness


@dataclass(frozen=True)
class _Spare:
    thread_id: str
    place: StartPlace
    is_ready: bool
    is_abandoned: bool
    asks_worktree: bool
    instructions: str


async def expect_start(
    pool: ConnectionPool, user_id: UUID, cwd: Path, *, role: str, model: engine.ModelRef | None,
    agent: AgentRef | None, branch: str | None,
) -> None:
    """Count a start the user is about to make as use of its place, so that the upkeep prepares a spare for it at once."""
    if is_preview():
        return
    place = StartPlace(user_id, str(cwd), branch or "", role, agent.id if agent else "", model)
    await asyncio.to_thread(_remember_place, pool, place)
    _upkeep_due.set()


async def start_thread(
    pool: ConnectionPool, user_id: UUID, cwd: Path, *, role: str, model: engine.ModelRef | None,
    agent: AgentRef | None, title: str | None, branch: str | None,
) -> engine.ThreadSummary:
    """A new thread of the user in *cwd*: a spare that fits and else, or with a *title*, one started now."""
    with perf.measure("session", "start") as detail:
        if is_preview():
            detail["spare"] = "preview"
            thread = await _start(pool, user_id, cwd, role, model, agent, title, branch)
            detail["thread"] = thread.thread_id
            _start_process_behind(thread.thread_id)
            return thread
        place = StartPlace(user_id, str(cwd), branch or "", role, agent.id if agent else "", model)
        detail["spare"] = "titled"
        thread = await _claim(pool, place, detail) if title is None else None
        if thread is None:
            try:
                thread = await _start(pool, user_id, cwd, role, model, agent, title, branch)
            except _NO_ROOM:
                if not await _give_up_all(pool):
                    if not await _await_preparation(pool):
                        raise
                    thread = await _claim(pool, place, detail) if title is None else None
                    if thread is None and not await _give_up_all(pool):
                        raise
                if thread is None:
                    thread = await _start(pool, user_id, cwd, role, model, agent, title, branch)
            _start_process_behind(thread.thread_id)
        detail["thread"] = thread.thread_id
        await asyncio.to_thread(_remember_place, pool, place)
        _upkeep_due.set()
        return thread


@asynccontextmanager
async def place_for_turn(
    pool: ConnectionPool, thread_id: str, starter: TurnStarter, message_key: str | None = None
) -> AsyncIterator[TurnPlace | None]:
    """`thread_workspaces.place_for_turn`, which gives the spares up when the thread's next worktree finds no room."""
    async with AsyncExitStack() as held:
        try:
            place = await held.enter_async_context(thread_workspaces.place_for_turn(pool, thread_id, starter, message_key))
        except _NO_ROOM:
            if not await _give_up_all(pool):
                raise
            place = await held.enter_async_context(thread_workspaces.place_for_turn(pool, thread_id, starter, message_key))
        yield place


async def inject(pool: ConnectionPool, thread_id: str, text: str, summary: str) -> None:
    """Give the thread's agent *text* where its next turn belongs; a running turn gets it between its steps."""
    async with place_for_turn(pool, thread_id, "work") as place:
        folder_note = await thread_workspaces.folder_note(pool, thread_id, place)
        await engine.inject(thread_id, text if folder_note is None else f"{folder_note.text}\n\n{text}", summary)
        if place is not None and folder_note is not None:
            await thread_workspaces.mark_folder_told(pool, thread_id, place)


async def _start(
    pool: ConnectionPool, user_id: UUID, cwd: Path, role: str, model: engine.ModelRef | None,
    agent: AgentRef | None, title: str | None, branch: str | None, spare_place: SparePlace | None = None,
) -> engine.ThreadSummary:
    return await user_threads.start_in_resolved_place(
        pool,
        ThreadOwners(pool, user_id),
        ThreadConfigs(pool),
        cwd,
        ThreadConfig(role=role, deviations=Deviations.of_model(model)),
        agent=agent,
        title=title,
        workspace_owner=str(user_id),
        branch=branch,
        spare_place=spare_place,
    )


def _start_process_behind(thread_id: str) -> None:
    """Start the thread's agent process without making the caller wait; a failure leaves it to the first message."""
    task = asyncio.create_task(_start_process(thread_id))
    _process_starts.add(task)
    task.add_done_callback(_process_starts.discard)


async def _start_process(thread_id: str) -> None:
    try:
        await engine.start_process(thread_id)
    except _FAILURES as exc:
        log.warning("The process of thread %s was not started early: %s", thread_id, exc)


async def _claim(
    pool: ConnectionPool, place: StartPlace, detail: dict[str, str | int | float | bool]
) -> engine.ThreadSummary | None:
    """The place's spare as a thread of the user; None without one that still is what a new thread would be.

    Notes in `detail["spare"]` that it was `used`, or why not.
    """
    spare = await asyncio.to_thread(_take, pool, place)
    if spare is None:
        detail["spare"] = "none"
        return None
    configs = ThreadConfigs(pool)
    thread = None
    refusal = "failed"
    try:
        config = await asyncio.to_thread(configs.get, spare.thread_id)
        agent = AgentRef(id=place.agent) if place.agent else None
        resolution, summary, workspace, targets = await asyncio.gather(
            engine.resolve(Path(place.cwd), place.role, Deviations.of_model(place.model), agent),
            engine.get_thread(spare.thread_id),
            thread_workspaces.reconciled_workspace_of(pool, spare.thread_id),
            _targets_of(spare),
        )
        is_same_setup = (
            config is not None
            and config.agent == resolution.agent
            # Not whether it has a workspace: a repository without a setup gives none though its role asks for one
            and resolution.worktree == spare.asks_worktree
            and _is_untouched(summary, workspace)
            and _fits_worktrees(workspace, targets)
        )
        is_current = is_same_setup and await asyncio.to_thread(
            _has_current_instructions, spare, Path(summary.cwd), workspace
        )
        if not is_current:
            refusal = "outdated" if is_same_setup else "changed"
        if is_current and place.model is not None and place.model != spare.place.model:
            await engine.set_model(spare.thread_id, place.model)
            await asyncio.to_thread(configs.set_model, spare.thread_id, place.model)
            summary = await engine.get_thread(spare.thread_id)
        thread = summary if is_current else None
    except _FAILURES as exc:
        log.warning("The spare thread %s could not be used: %s", spare.thread_id, exc)
    detail["spare"] = refusal if thread is None else "used"
    if thread is None:
        await asyncio.to_thread(_abandon, pool, spare.thread_id)
        return None
    await asyncio.to_thread(ThreadOwners(pool, place.user_id).reveal_spare, spare.thread_id)
    return user_threads.with_record(thread, config)


async def _targets_of(spare: _Spare) -> factory_workspaces.WorkspaceTargets | None:
    return await thread_workspaces.workspace_targets(Path(spare.place.cwd)) if spare.asks_worktree else None


def _fits_worktrees(workspace: ThreadWorkspace | None, targets: factory_workspaces.WorkspaceTargets | None) -> bool:
    """Whether a new thread would have a workspace or none as the spare does."""
    if targets is None:
        return True
    if workspace is not None:
        return targets.no_worktree != "off"  # without a setup on the default branch another branch still gives worktrees
    return targets.current is None or targets.no_worktree is not None


def _is_untouched(thread: engine.ThreadSummary, workspace: ThreadWorkspace | None) -> bool:
    if thread.status not in engine.TURN_STARTING_STATUSES:
        return False
    return workspace is None or (workspace.state == "open" and workspace.path == thread.cwd and workspace.conflict is None)


def _instructions(folder: Path) -> str:
    """A hash of the instruction files an agent in *folder* reads: its own and those of the folders above."""
    digest = hashlib.sha256()
    for file in (directory / name for directory in (folder, *folder.parents) for name in INSTRUCTION_FILES):
        digest.update(hashlib.sha256(file.read_bytes()).digest() if file.is_file() else b"none")
    return digest.hexdigest()


def _has_current_instructions(spare: _Spare, folder: Path, workspace: ThreadWorkspace | None) -> bool:
    """Whether the spare's process was started with the instruction files its folder and its target branch have now."""
    # By content and not by commit, as the factory syncs a resting worktree too.
    if _instructions(folder) != spare.instructions:
        return False
    if workspace is None or workspace.path is None or workspace.behind == 0:
        return True
    target = f"refs/heads/{workspace.target}"
    return git_ok(Path(workspace.path), "diff", "--quiet", "HEAD", target, "--", *INSTRUCTION_FILES)


async def keep_forever(pool: ConnectionPool) -> None:
    """Run `keep` again and again until cancelled, at once after a start or an expected one in this worker."""
    while True:
        is_asked_for = _upkeep_due.is_set()
        _upkeep_due.clear()
        is_held_elsewhere = False
        try:
            is_held_elsewhere = not await keep(pool)
        except Exception:
            log.exception("The upkeep of the spare threads failed")
        if is_asked_for and is_held_elsewhere:
            await asyncio.sleep(UPKEEP_RETRY_SECONDS)
            _upkeep_due.set()
        with suppress(TimeoutError):
            await asyncio.wait_for(_upkeep_due.wait(), UPKEEP_SECONDS)


async def keep(pool: ConnectionPool) -> bool:
    """Have one up-to-date spare for each of the places used last, as many as the machine allows, and no other.

    False when another worker is at it.
    """
    async with follow_up_lock(pool, _UPKEEP_LOCK) as is_locked:
        if not is_locked:
            return False
        limit = (await asyncio.to_thread(machine_settings)).agent_slots // SLOTS_PER_SPARE
        missing = {place.key: place for place in await asyncio.to_thread(_places_in_use, pool, limit)}
        for spare in await asyncio.to_thread(_spares, pool):
            if not spare.is_ready and not spare.is_abandoned:
                missing.pop(spare.place.key, None)  # being prepared or claimed: a second one waits for the next round
                continue
            place = missing.get(spare.place.key)
            is_wanted = spare.is_ready and place is not None and place.is_served_by(spare.place.model)
            if is_wanted and await _is_refreshed(pool, spare):
                del missing[spare.place.key]
            else:
                await _discard(pool, spare)
        for place in missing.values():
            await _prepare(pool, place)
    return True


async def _prepare(pool: ConnectionPool, place: StartPlace) -> None:
    """Start a spare for the place, with its process; a place that is refused is forgotten until it is used again."""
    agent = AgentRef(id=place.agent) if place.agent else None
    thread = None
    try:
        resolution = await engine.resolve(Path(place.cwd), place.role, Deviations.of_model(place.model), agent)
        thread = await _start(
            pool, place.user_id, Path(place.cwd), place.role, place.model, agent, None, place.branch or None,
            spare_place=SparePlace(place.cwd, place.branch, place.role, place.agent, _json(place.model)),
        )
        # Before the process reads them: a change in between replaces the spare once too often, never too rarely
        instructions = await asyncio.to_thread(_instructions, Path(thread.cwd))
        await engine.start_process(thread.thread_id)
    except _FAILURES as exc:
        log.warning("No spare thread for %s: %s", place.cwd, exc)
        if thread is not None:
            await asyncio.to_thread(_abandon, pool, thread.thread_id)
        if not isinstance(exc, UpstreamUnavailable):
            await asyncio.to_thread(_forget_place, pool, place)
        return
    await asyncio.to_thread(_mark_ready, pool, thread.thread_id, resolution.worktree, instructions)


async def _is_refreshed(pool: ConnectionPool, spare: _Spare) -> bool:
    """Bring the spare up to date, with its process running; False when it needs replacing."""
    try:
        workspace = await thread_workspaces.reconciled_workspace_of(pool, spare.thread_id)
        thread = await engine.get_thread(spare.thread_id)
        if not _is_untouched(thread, workspace) or not _fits_worktrees(workspace, await _targets_of(spare)):
            return False
        if not await asyncio.to_thread(_has_current_instructions, spare, Path(thread.cwd), workspace):
            return False
        is_behind = workspace is not None and workspace.behind > 0
        if is_behind and await factory_workspaces.sync_workspace(workspace.id) is not None:
            return False
        await engine.start_process(spare.thread_id)
    except UpstreamUnavailable as exc:  # no reason to replace it: the next round asks again
        log.warning("The spare thread %s was not checked: %s", spare.thread_id, exc)
    except _FAILURES as exc:
        log.warning("The spare thread %s was not brought up to date: %s", spare.thread_id, exc)
        return False
    return True


async def _give_up_all(pool: ConnectionPool) -> bool:
    """Discard every ready spare to make room; whether any went."""
    if is_preview():
        return False
    ready = [spare for spare in await asyncio.to_thread(_spares, pool) if spare.is_ready]
    return any([await _discard(pool, spare) for spare in ready])


async def _await_preparation(pool: ConnectionPool) -> bool:
    """Wait a bounded time for the spares being prepared, which hold room and cannot be given up yet; whether any was."""
    was_preparing = False
    with suppress(TimeoutError):
        async with asyncio.timeout(PREPARATION_WAIT_SECONDS):
            while any(not spare.is_ready and not spare.is_abandoned for spare in await asyncio.to_thread(_spares, pool)):
                was_preparing = True
                await asyncio.sleep(PREPARATION_POLL_SECONDS)
    return was_preparing


async def _discard(pool: ConnectionPool, spare: _Spare) -> bool:
    """Delete the spare's thread and release its workspace; False when it was claimed meanwhile or the deletion failed."""
    if spare.is_ready and not await asyncio.to_thread(_withdraw, pool, spare.thread_id):
        return False
    owners = ThreadOwners(pool, spare.place.user_id)
    try:
        await user_threads.delete(pool, owners, ThreadImports(pool), spare.thread_id)
    except engine.ThreadNotFound:
        await asyncio.to_thread(owners.forget, spare.thread_id)
    except _FAILURES as exc:  # tried again as an abandoned one
        log.warning("The spare thread %s was not deleted: %s", spare.thread_id, exc)
        return False
    return True


def _json(model: engine.ModelRef | None) -> Jsonb | None:
    return None if model is None else Jsonb(model.model_dump(mode="json"))


def _place(user_id: UUID, cwd: str, branch: str, role: str, agent: str, model: object) -> StartPlace:
    return StartPlace(user_id, cwd, branch, role, agent, None if model is None else engine.ModelRef.model_validate(model))


def _remember_place(pool: ConnectionPool, place: StartPlace) -> None:
    """Count a start as use of the place; a failure is only logged, as the thread has started."""
    try:
        with pool.connection() as connection:
            connection.execute(
                "INSERT INTO thread_start_places (user_id, cwd, branch, role, agent, model) VALUES (%s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (user_id, cwd, branch, role, agent)"
                " DO UPDATE SET model = EXCLUDED.model, last_used_at = now()",
                (*place.key, _json(place.model)),
            )
    except psycopg.Error:
        log.exception("The start in %s was not noted", place.cwd)


def _forget_place(pool: ConnectionPool, place: StartPlace) -> None:
    with pool.connection() as connection:
        connection.execute(
            "DELETE FROM thread_start_places WHERE (user_id, cwd, branch, role, agent) = (%s, %s, %s, %s, %s)", place.key
        )


def note_use(pool: ConnectionPool, thread_id: str) -> None:
    """Count a message to the thread as use of the places in its workspace's repository.

    A failure is only logged: the message was sent, and an error would have the user send it again.
    """
    try:
        with pool.connection() as connection:
            connection.execute(
                "UPDATE thread_start_places place SET last_used_at = now() FROM thread_workspaces workspace"
                " JOIN agent_threads owner USING (thread_id)"
                " WHERE workspace.thread_id = %s AND place.cwd = workspace.repo AND place.user_id = owner.user_id"
                # Work in older threads does not revive a place left alone for that long.
                " AND place.last_used_at > now() - %s",
                (thread_id, KEPT_FOR),
            )
    except psycopg.Error:
        log.exception("The message to thread %s was not noted as use of its place", thread_id)


def _places_in_use(pool: ConnectionPool, limit: int) -> list[StartPlace]:
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT user_id, cwd, branch, role, agent, model FROM thread_start_places"
            " WHERE last_used_at > now() - %s ORDER BY last_used_at DESC LIMIT %s",
            (KEPT_FOR, limit),
        ).fetchall()
    return [_place(*row) for row in rows]


def _mark_ready(pool: ConnectionPool, thread_id: str, asks_worktree: bool, instructions: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE thread_spares SET is_ready = true, changed_at = now(), asks_worktree = %s, instructions = %s"
            " WHERE thread_id = %s",
            (asks_worktree, instructions, thread_id),
        )


def _abandon(pool: ConnectionPool, thread_id: str) -> None:
    """Have the next upkeep delete the withdrawn or unfinished spare."""
    with pool.connection() as connection:
        connection.execute("UPDATE thread_spares SET changed_at = '-infinity' WHERE thread_id = %s", (thread_id,))


def _withdraw(pool: ConnectionPool, thread_id: str) -> bool:
    """Take the spare out of reach of claims; False when it was no longer ready."""
    with pool.connection() as connection:
        cursor = connection.execute(
            "UPDATE thread_spares SET is_ready = false, changed_at = now() WHERE thread_id = %s AND is_ready", (thread_id,)
        )
    return cursor.rowcount == 1


def _take(pool: ConnectionPool, place: StartPlace) -> _Spare | None:
    """Withdraw a ready spare of the place for this caller alone."""
    for spare in _spares(pool):
        if (
            spare.is_ready
            and spare.place.key == place.key
            and place.is_served_by(spare.place.model)
            and _withdraw(pool, spare.thread_id)
        ):
            return spare
    return None


def _spares(pool: ConnectionPool) -> list[_Spare]:
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT thread_id, is_ready, changed_at < now() - %s, asks_worktree, instructions,"
            " user_id, cwd, branch, role, agent, model"
            " FROM thread_spares JOIN agent_threads USING (thread_id) ORDER BY changed_at",
            (ABANDONED_AFTER,),
        ).fetchall()
    return [
        _Spare(thread_id, _place(*place), is_ready, is_abandoned, asks_worktree, instructions)
        for thread_id, is_ready, is_abandoned, asks_worktree, instructions, *place in rows
    ]
