"""Tells which sessions started a factory wave, and for which a subagent works now. Reads files: call it in a thread."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote

from lib.factory_client.factory_changes import factory_home

# Kept for good: the first line of a wave's log never changes.
_origin_by_log: dict[Path, str | None] = {}


def supervisor_session_ids() -> set[str]:
    logs = (factory_home() / "waves").glob("*/wave.jsonl")
    origins = (_origin_of(log) for log in logs)
    return {origin for origin in origins if origin is not None}


def sessions_with_subagents() -> set[str]:
    """The sessions a scout or explainer works for now, not counting those that work for waves, tasks and plans."""
    locks = (factory_home() / "scouts").glob("session-*/*/lock")
    return {unquote(lock.parts[-3].removeprefix("session-")) for lock in locks if _is_held(lock)}


def _is_held(lock: Path) -> bool:
    try:
        pid, started = lock.read_text(encoding="utf-8").split()
        stat = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (OSError, ValueError):  # released or replaced meanwhile, or its process ended
        return False
    # The start time (field 22) tells a reused pid. The command's name in parentheses may hold spaces, so count behind it.
    return stat[stat.rindex(")") + 2 :].split(" ")[19] == started


def _origin_of(log: Path) -> str | None:
    """The session that declared the wave, None when its log names none or cannot be read yet."""
    if log in _origin_by_log:
        return _origin_by_log[log]
    try:
        with log.open(encoding="utf-8") as lines:
            origin = json.loads(lines.readline())["data"].get("origin")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    _origin_by_log[log] = origin if isinstance(origin, str) else None
    return _origin_by_log[log]
