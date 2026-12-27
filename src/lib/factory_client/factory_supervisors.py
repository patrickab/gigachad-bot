"""Which sessions started a factory wave (the app calls them supervisors), and for which a subagent of the factory works now.

- Read from the first line of each wave's log (`<factory home>/waves/<wave id>/wave.jsonl`), whose `data.origin` is the
  harness session id that declared the wave. That line never changes, so each wave is read once per process; asking the
  factory CLI for its waves instead takes over a minute
- A subagent (scout, explainer) works while the process its lock `<factory home>/scouts/session-<session id>/<id>/lock` names
  runs; the lock's form is memory-store's (`ts/lock.ts`). It outlives the turn that started it
- A wave whose log is missing, empty or broken counts for nothing and is read again on the next call

Blocking file reads: call it in a thread.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote

from lib.factory_client.factory_changes import factory_home

_origin_by_log: dict[Path, str | None] = {}


def supervisor_session_ids() -> set[str]:
    """The harness session ids that started a wave; empty without a factory."""
    logs = (factory_home() / "waves").glob("*/wave.jsonl")
    origins = (_origin_of(log) for log in logs)
    return {origin for origin in origins if origin is not None}


def sessions_with_subagents() -> set[str]:
    """The harness session ids a scout or explainer works for now; those of waves, tasks and plans are not theirs."""
    locks = (factory_home() / "scouts").glob("session-*/*/lock")
    return {unquote(lock.parts[-3].removeprefix("session-")) for lock in locks if _is_held(lock)}


def _is_held(lock: Path) -> bool:
    try:
        pid, started = lock.read_text(encoding="utf-8").split()
        stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (OSError, ValueError):  # released or replaced meanwhile, or its process ended
        return False
    # Field 22, counted behind the command's name in parentheses, which may hold spaces. A reused pid has another one.
    return stat[stat.rindex(")") + 2 :].split(" ")[19] == started


def _origin_of(log: Path) -> str | None:
    """The session that declared the wave of *log*; None when the wave names none."""
    if log in _origin_by_log:
        return _origin_by_log[log]
    try:
        with log.open(encoding="utf-8") as lines:
            origin = json.loads(lines.readline())["data"].get("origin")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    _origin_by_log[log] = origin if isinstance(origin, str) else None
    return _origin_by_log[log]
