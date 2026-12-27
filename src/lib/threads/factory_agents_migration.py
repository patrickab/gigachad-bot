"""One-time migration, removable: hides the sessions named in the factory's old record `<factory home>/agent-threads`.

- Contract factory-agent-visibility. Earlier factory releases listed their agents' sessions and named each in the
  record, one id per line; now the factory creates them hidden in the engine
- `migrate` runs at the start of every sweep round (`lib.threads.factory_sessions`), sets each recorded session hidden in
  the engine and answers the recorded ids, which the sweep never adopts, whatever the engine says of them
- What the engine cannot hide yet is tried again in a later round. A process sets each id once
- The record is removed once every id is done and it was not written to for `QUIET_SECONDS`: backends of an earlier
  release adopt every factory agent as soon as it is missing, and factories of an earlier release still append to it. A
  record that appears again is handled the same way
- Safe in several workers and instances at once. Writes nothing to the database
- A preview changes neither the engine nor the record: its engine may be its own, where every id is unknown
- Removable once both hosts, the main machine and rechenknecht420-1, ran it: on each the record is gone and stays gone.
  With it go its call in `factory_sessions.sweep`, `tests/test_factory_agents_migration.py`, the record's cases in
  `tests/test_engine_choice.py`, its entry in `pyproject.toml` and `agent-threads` in `_UNFOLLOWED_HOME_ENTRIES` of
  `src/lib/factory_client/factory_changes.py`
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
QUIET_SECONDS = 24 * 60 * 60

# The recorded sessions this process set hidden, or found gone.
_done_ids: set[str] = set()
# Why the last round could not finish, once warned about; None while nothing is in the way.
_warned_problem: str | None = None


async def migrate() -> set[str] | None:
    """Hide the recorded sessions in the engine; their ids, None while the record cannot be read."""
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
    """The ids in the record; empty when there is none, `OSError` when it exists but cannot be read."""
    try:
        return set(_record_path().read_text().split())
    except FileNotFoundError:
        return set()


async def _hide(session_ids: set[str]) -> str | None:
    """Set the sessions hidden in the engine; why some are left for a later round, None when all are done.

    An unavailable engine ends the round, so a dead one costs one timeout instead of one per session.
    """
    problem = None
    for session_id in session_ids:
        try:
            await engine.set_visibility(session_id, "hidden")
        except engine.ThreadNotFound:
            log.debug("Factory agent session %s is gone", session_id)
        except engine.EngineUnavailable as exc:
            return f"{type(exc).__name__}: {exc}"
        except (engine.EngineRejected, engine.EngineBadResponse) as exc:
            problem = f"{type(exc).__name__}: {exc}"
            continue
        _done_ids.add(session_id)
    return problem


def _remove_quiet_record() -> None:
    """Remove the record unless it was written to lately, which includes any line added since it was read."""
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
