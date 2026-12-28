"""Migration of the factory's old record of its agents' sessions: hides each of them in the engine, then removes the record.

Can go once the record `<factory home>/agent-threads` is gone for good on every host.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from config import is_preview
from lib.factory_client.factory_changes import factory_home
from lib.threads import engine

if TYPE_CHECKING:
    from pathlib import Path

log = logging.getLogger(__name__)

AGENT_THREADS_FILE = "agent-threads"
# Factories of an earlier release still append to the record.
QUIET_SECONDS = 24 * 60 * 60

# The recorded sessions this process set hidden, or found gone.
_done_ids: set[str] = set()
_warned_problem: str | None = None


async def migrate() -> set[str] | None:
    """Hide the recorded sessions in the engine, as far as it can now; their ids, None while the record cannot be read.

    A preview changes nothing, neither in the engine nor in the record.
    """
    try:
        recorded_ids = await asyncio.to_thread(_recorded_ids)
    except OSError as exc:
        _warn_once(f"the record cannot be read, nothing is adopted: {exc}")
        return None
    if is_preview():
        return recorded_ids
    problem = await _hide(recorded_ids - _done_ids)
    _warn_once(problem)
    if problem is None:
        await asyncio.to_thread(_remove_quiet_record)
    return recorded_ids


def _record_path() -> Path:
    return factory_home() / AGENT_THREADS_FILE


def _recorded_ids() -> set[str]:
    try:
        return set(_record_path().read_text().split())
    except FileNotFoundError:
        return set()


async def _hide(session_ids: set[str]) -> str | None:
    """Hide the sessions in the engine; why some are left for a later round, None when all are done."""
    problem = None
    for session_id in session_ids:
        try:
            await engine.set_visibility(session_id, "hidden")
        except engine.ThreadNotFound:
            log.debug("Factory agent session %s is gone", session_id)
        except engine.EngineUnavailable as exc:
            # The rest would each wait for their own timeout.
            return f"{type(exc).__name__}: {exc}"
        except (engine.EngineRejected, engine.EngineBadResponse) as exc:
            problem = f"{type(exc).__name__}: {exc}"
            continue
        _done_ids.add(session_id)
    return problem


def _remove_quiet_record() -> None:
    """Remove the record unless it was written to lately, so also when a line was added since it was read."""
    record = _record_path()
    try:
        quiet_seconds = time.time() - record.stat().st_mtime
    except FileNotFoundError:
        return
    if quiet_seconds > QUIET_SECONDS:
        record.unlink(missing_ok=True)
        log.info("Removed %s: every session in it is hidden in the engine", record)


def _warn_once(problem: str | None) -> None:
    global _warned_problem
    if problem is not None and problem != _warned_problem:
        log.warning("Hiding the recorded factory agents is unfinished and tried again: %s", problem)
    _warned_problem = problem
