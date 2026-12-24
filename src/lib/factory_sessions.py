"""Terminal Pi sessions become the owner's threads: a background sweep adopts each settled one the engine knows.

- Adoption, in development and production: every terminal session (`thread_imports.terminal_sessions`: a file in the
  live session root, never an engine-created thread's file) that no user owns, that the engine knows under its file's
  id and that was created at least `ADOPTION_GRACE_SECONDS` ago becomes the owner's thread (`ThreadOwners.adopt`),
  announced to the adopting worker's sockets through the `announce` callback the backend hands to `start`
- The files are looked at first and the engine is asked per session left to adopt, so a sweep with none, the usual
  one, makes no engine call. A session moved from the retired engine answers under its old thread id: never adopted
- Engine-created threads are never adopted: development and production share one engine but not a database, so an
  unowned one may be the other instance's user's thread. Files an earlier engine wrote flat into the session root fall
  outside the terminal layout; the Pi engine nests its threads like terminal sessions, so the record of created
  threads every backend of the host appends to (`lib.thread_owners.created_thread_ids`) names them; an unreadable
  record means nothing is adopted that round. A thread created before the record existed, or through a genai-host no
  backend drove, has no line and is adopted like a terminal session
- The grace keeps adoption off a session a running create, fork or side question has yet to register (and record)
- Provides `start(pool, announce)`/`stop()` for the backend lifespan: `sweep(pool)` now and every `SWEEP_SECONDS`
- All threads belong to the owner: the user whose `users.tailscale_login` is the configured owner login
  (`config.session_owner_login`), however many users exist. With no login configured or no row for it yet
  (`users` fills on a login's first request), the sweep adopts nothing and warns once per reason, again only after
  the owner resolved in between; it never creates a user or picks another one
- One backend worker adopts at a time (a Postgres advisory lock)
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import contextlib
from datetime import UTC, datetime, timedelta
import logging
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from config import session_owner_login
from lib import engine
from lib.thread_imports import terminal_sessions
from lib.thread_owners import ThreadOwners, created_thread_ids

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

SWEEP_SECONDS = 30
# A create, fork or side question registers its thread right after the engine made it; adoption waits this long.
ADOPTION_GRACE_SECONDS = 60
_AGENT_DIR = Path.home() / ".pi" / "agent"
_LOCK_KEY = "factory_sessions.sweep"

# Tells an owner's sockets that the thread's summary changed.
Announce = Callable[[UUID, str], None]
# Why the last sweep found no owner, once warned about; None while the owner resolves.
_warned_owner_problem: str | None = None
# Why the last adoption could not read the record of created threads, once warned about; None while it reads.
_warned_record_problem: str | None = None


def terminal_session_roots(agent_dir: Path = _AGENT_DIR) -> tuple[Path, ...]:
    """The live terminal Pi sessions the sweep adopts."""
    return (agent_dir / "sessions",)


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


async def sweep(pool: ConnectionPool, agent_dir: Path = _AGENT_DIR, announce: Announce | None = None) -> int:
    """Adopts every settled terminal session the engine knows and no user owns (`_adopt_sessions`); the number adopted.

    0 without adopting while another worker holds the sweep lock.
    """
    with pool.connection() as connection:
        (locked,) = connection.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (_LOCK_KEY,)).fetchone()
        if not locked:
            return 0
        try:
            return await _adopt_sessions(pool, agent_dir, announce)
        finally:
            connection.execute("SELECT pg_advisory_unlock(hashtext(%s))", (_LOCK_KEY,))


def _created_thread_ids() -> set[str] | None:
    """The record of created threads; None, warned once per reason, while it cannot be read."""
    global _warned_record_problem
    try:
        created = created_thread_ids()
    except OSError as exc:
        problem = f"{type(exc).__name__}: {exc}"
        if problem != _warned_record_problem:
            log.warning("Adoption skipped until the record of created threads reads: %s", problem)
            _warned_record_problem = problem
        return None
    _warned_record_problem = None
    return created


async def _adopt_sessions(pool: ConnectionPool, agent_dir: Path, announce: Announce | None) -> int:
    """Makes every settled terminal session the engine knows and no user owns the owner's thread; the number adopted."""
    owner = await asyncio.to_thread(_owner, pool)
    if owner is None:
        return 0
    created = await asyncio.to_thread(_created_thread_ids)
    if created is None:
        return 0
    owners = ThreadOwners(pool, owner)
    listings = await asyncio.to_thread(terminal_sessions, terminal_session_roots(agent_dir))
    registered = await asyncio.to_thread(owners.registered)
    candidate_ids = {listing.header.session_id for listing in listings} - created - registered
    sessions = await _known_sessions(candidate_ids)
    created_before = datetime.now(UTC) - timedelta(seconds=ADOPTION_GRACE_SECONDS)
    adoptable = [
        session.thread_id
        for session in sessions
        if datetime.fromisoformat(session.created_at) < created_before
    ]
    adopted = [thread_id for thread_id in adoptable if await asyncio.to_thread(owners.adopt, thread_id)]
    if announce is not None:
        for thread_id in adopted:
            announce(owner, thread_id)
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


async def _sweep_forever(pool: ConnectionPool, announce: Announce) -> None:
    while True:
        try:
            if count := await sweep(pool, announce=announce):
                log.info("Adopted %d sessions", count)
        except Exception:
            log.exception("Session sweep failed")
        await asyncio.sleep(SWEEP_SECONDS)


_sweeper: asyncio.Task[None] | None = None


def start(pool: ConnectionPool, announce: Announce) -> None:
    """Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime; *announce* tells owners."""
    global _sweeper
    _sweeper = asyncio.create_task(_sweep_forever(pool, announce), name="factory-session-sweep")


async def stop() -> None:
    global _sweeper
    if _sweeper:
        _sweeper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _sweeper
        _sweeper = None
