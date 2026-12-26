"""Terminal Pi sessions become the owner's threads: a background sweep adopts each settled one the engine knows.

- Adoption, in development and production: every terminal session (`thread_imports.terminal_sessions`: a file in the
  live session root, never an engine-created thread's file) that no user owns, that the engine knows under its file's
  id and that was created at least `ADOPTION_GRACE_SECONDS` ago becomes the owner's thread (`ThreadOwners.adopt`,
  which announces it to every worker)
- Never a factory agent's session, which the factory names in its record `<factory home>/agent-threads` (contract
  factory-agent-threads), one session id per line: those adopted before they were in it are hidden from lists, still
  owned (`ThreadOwners.hide_factory_agents`). An unreadable record means nothing is adopted or hidden that round
- The files are looked at first and the engine is asked per session left to adopt, so a sweep with none, the usual
  one, makes no engine call. A session moved from the retired engine answers under its old thread id: never adopted
- Engine-created threads are never adopted: development and production share one engine but not a database, so an
  unowned one may be the other instance's user's thread. Files an earlier engine wrote flat into the session root fall
  outside the terminal layout; the Pi engine nests its threads like terminal sessions, so the record of created
  threads every backend of the host appends to (`lib.thread_owners.created_thread_ids`) names them; an unreadable
  record means nothing is adopted that round. A thread created before the record existed, or through a genai-host no
  backend drove, has no line and is adopted like a terminal session
- The grace keeps adoption off a session a running create, fork or side question has yet to register (and record)
- Provides `start(pool)`/`stop()` for the backend lifespan: `sweep(pool)` now and every `SWEEP_SECONDS`
- All threads belong to the owner: the user whose `users.tailscale_login` is the configured owner login
  (`config.session_owner_login`), however many users exist. With no login configured or no row for it yet
  (`users` fills on a login's first request), the sweep adopts nothing and warns once per reason, again only after
  the owner resolved in between; it never creates a user or picks another one
- Every backend worker sweeps, also at the same time: `ThreadOwners.adopt` lets one of them win each thread, and only
  that one announces it
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
from typing import TYPE_CHECKING

from config import pi_agent_dir, session_owner_login
from lib import engine
from lib.factory_changes import factory_home
from lib.thread_imports import terminal_sessions
from lib.thread_owners import ThreadOwners, created_thread_ids

if TYPE_CHECKING:
    from pathlib import Path
    from uuid import UUID

    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

SWEEP_SECONDS = 30
AGENT_THREADS_FILE = "agent-threads"
# A create, fork or side question registers its thread right after the engine made it; adoption waits this long.
ADOPTION_GRACE_SECONDS = 60

# Why the last sweep found no owner, once warned about; None while the owner resolves.
_warned_owner_problem: str | None = None
# Why the last adoption could not read a record of sessions to leave out, once warned about; None while both read.
_warned_record_problem: str | None = None


def terminal_session_roots() -> tuple[Path, ...]:
    """The live terminal Pi sessions the sweep adopts."""
    return (pi_agent_dir() / "sessions",)


def _owner(pool: ConnectionPool) -> UUID | None:
    """The user of the configured owner login; None, warned once per reason, while it does not resolve."""
    global _warned_owner_problem
    login = session_owner_login()
    if login is None:
        problem = "no owner login is configured (GIGACHAD_SESSION_OWNER_LOGIN)"
    else:
        with pool.connection() as connection:
            row = connection.execute("SELECT id FROM users WHERE tailscale_login = %s", (login,)).fetchone()
        if row is not None:
            _warned_owner_problem = None
            return row[0]
        problem = f"the owner login {login} has no user yet"
    if problem != _warned_owner_problem:
        log.warning("Session sweep skipped until the owner resolves: %s", problem)
        _warned_owner_problem = problem
    return None


@dataclass(frozen=True)
class _RecordedSessions:
    """The session ids of the two records: threads a backend created and threads of factory agents."""

    created: set[str]
    factory_agents: set[str]


def _factory_agent_ids() -> set[str]:
    """The ids in the factory's record; empty when there is none yet, `OSError` when it exists but cannot be read."""
    try:
        return set((factory_home() / AGENT_THREADS_FILE).read_text().split())
    except FileNotFoundError:
        return set()


def _recorded_sessions() -> _RecordedSessions | None:
    """Both records; None, warned once per reason, while one cannot be read."""
    global _warned_record_problem
    try:
        recorded = _RecordedSessions(created_thread_ids(), _factory_agent_ids())
    except OSError as exc:
        problem = f"{type(exc).__name__}: {exc}"
        if problem != _warned_record_problem:
            log.warning("Adoption skipped until the records of created and factory agent threads read: %s", problem)
            _warned_record_problem = problem
        return None
    _warned_record_problem = None
    return recorded


async def sweep(pool: ConnectionPool) -> int:
    """Makes every settled terminal session the engine knows and no user owns the owner's thread; the number adopted.

    Factory agent sessions are left out, and those the owner already has are hidden from lists.
    """
    owner = await asyncio.to_thread(_owner, pool)
    if owner is None:
        return 0
    recorded = await asyncio.to_thread(_recorded_sessions)
    if recorded is None:
        return 0
    owners = ThreadOwners(pool, owner)
    listings = await asyncio.to_thread(terminal_sessions, terminal_session_roots())
    agent_files = {
        listing.header.session_id: listing.path
        for listing in listings
        if listing.header.session_id in recorded.factory_agents
    }
    if hidden_count := await asyncio.to_thread(owners.hide_factory_agents, agent_files):
        log.info("Hid %d factory agent sessions", hidden_count)
    registered = await asyncio.to_thread(owners.registered)
    session_ids = {listing.header.session_id for listing in listings}
    candidate_ids = session_ids - recorded.created - recorded.factory_agents - registered
    sessions = await _known_sessions(candidate_ids)
    created_before = datetime.now(UTC) - timedelta(seconds=ADOPTION_GRACE_SECONDS)
    adoptable = [
        session.thread_id
        for session in sessions
        if datetime.fromisoformat(session.created_at) < created_before
    ]
    adopted = [thread_id for thread_id in adoptable if await asyncio.to_thread(owners.adopt, thread_id)]
    return len(adopted)


async def _known_sessions(session_ids: set[str]) -> list[engine.ThreadSummary]:
    """The sessions the engine serves under these very ids, newest first."""
    sessions: list[engine.ThreadSummary] = []
    for session_id in session_ids:
        with contextlib.suppress(engine.ThreadNotFound):
            session = await engine.get_thread(session_id)
            is_served_under_its_own_id = session.thread_id == session_id
            if is_served_under_its_own_id:
                sessions.append(session)
    return sorted(
        sessions,
        key=lambda session: (datetime.fromisoformat(session.updated_at), session.thread_id),
        reverse=True,
    )


async def _sweep_forever(pool: ConnectionPool) -> None:
    while True:
        try:
            if count := await sweep(pool):
                log.info("Adopted %d sessions", count)
        except Exception:
            log.exception("Session sweep failed")
        await asyncio.sleep(SWEEP_SECONDS)


_sweeper: asyncio.Task[None] | None = None


def start(pool: ConnectionPool) -> None:
    """Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime."""
    global _sweeper
    _sweeper = asyncio.create_task(_sweep_forever(pool), name="factory-session-sweep")


async def stop() -> None:
    global _sweeper
    if _sweeper:
        _sweeper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _sweeper
        _sweeper = None
