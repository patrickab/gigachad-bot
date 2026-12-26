"""Which sessions started a factory wave: the app calls them supervisors.

- Read from the first line of each wave's log (`<factory home>/waves/<wave id>/wave.jsonl`), whose `data.origin` is the
  harness session id that declared the wave. That line never changes, so each wave is read once per process; asking the
  factory CLI for its waves instead takes over a minute
- A wave whose log is missing, empty or broken counts for nothing and is read again on the next call

Blocking file reads: call it in a thread.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from lib.factory_client.factory_changes import factory_home

if TYPE_CHECKING:
    from pathlib import Path

_origin_by_log: dict[Path, str | None] = {}


def supervisor_session_ids() -> set[str]:
    """The harness session ids that started a wave; empty without a factory."""
    logs = (factory_home() / "waves").glob("*/wave.jsonl")
    origins = (_origin_of(log) for log in logs)
    return {origin for origin in origins if origin is not None}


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
