"""Tells which sessions started a factory wave, and for which a subagent works now. Reads files: call it in a thread."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING
from urllib.parse import unquote

from lib.factory_client.factory_changes import factory_home
from lib.foundation.process_owner import process_stat

if TYPE_CHECKING:
    from pathlib import Path

# Kept for good: the first line of a wave's log never changes.
_origin_by_log: dict[str, str | None] = {}


def supervisor_session_ids() -> set[str]:
    waves = f"{factory_home()}/waves"
    try:
        names = os.listdir(waves)
    except FileNotFoundError:
        return set()
    # A wave's id has no dot: the other entries are its runner's files, which hold no log.
    origins = (_origin_of(f"{waves}/{name}/wave.jsonl") for name in names if "." not in name)
    return {origin for origin in origins if origin is not None}


def sessions_with_subagents() -> set[str]:
    """The sessions a scout works for now, not counting those that work for waves, tasks and plans."""
    locks = (factory_home() / "scouts").glob("session-*/*/lock")
    return {unquote(lock.parts[-3].removeprefix("session-")) for lock in locks if _is_held(lock)}


def _is_held(lock: Path) -> bool:
    try:
        pid, started = lock.read_text(encoding="utf-8").split()
        stat = process_stat(int(pid))
    except (OSError, ValueError):  # released or replaced meanwhile
        return False
    return stat is not None and str(stat.start_ticks) == started


def _origin_of(log: str) -> str | None:
    """The session that declared the wave, None when its log names none or cannot be read yet."""
    if log in _origin_by_log:
        return _origin_by_log[log]
    try:
        with open(log, encoding="utf-8") as lines:
            origin = json.loads(lines.readline())["data"].get("origin")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    _origin_by_log[log] = origin if isinstance(origin, str) else None
    return _origin_by_log[log]
