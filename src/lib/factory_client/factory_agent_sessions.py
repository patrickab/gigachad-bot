"""Where the factory records an agent's session: its own file and the engine threads it ran as.

- Reads two files `packages/agent-factory/src/agents/agent-runs.ts` writes (change their format only with this module):
  `<factory home>/agents/*.jsonl`, one launch per line with `session: {dir, id}`, and `<dir>/thread.json`,
  `{factory session id: [engine session id, ...]}`, oldest first
- A session's folder is remembered, a launch log is read again only when its size changed (they are append-only);
  the thread list is read on every call, as a one-run role's session gains a thread per run

Blocking file reads: call it in a thread.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path

from lib.factory_client.factory_changes import factory_home

_dir_by_session_id: dict[str, Path] = {}
_read_log_sizes: dict[str, int] = {}


@dataclass(frozen=True)
class RecordedSession:
    """`own_file` is the session's file in its folder, None when the role writes none or not yet."""

    own_file: Path | None
    thread_ids: list[str]


def recorded_session(session_id: str) -> RecordedSession | None:
    """The factory's session *session_id*, None when no launch records it."""
    if session_id not in _dir_by_session_id:
        _read_changed_launch_logs()
    folder = _dir_by_session_id.get(session_id)
    if folder is None:
        return None
    own_file = next(folder.glob(f"*_{session_id}.jsonl"), None)
    return RecordedSession(own_file=own_file, thread_ids=_thread_ids(folder, session_id))


def _read_changed_launch_logs() -> None:
    logs_folder = factory_home() / "agents"
    if not logs_folder.is_dir():
        return
    with os.scandir(logs_folder) as entries:
        for entry in entries:
            if not entry.name.endswith(".jsonl"):
                continue
            size = entry.stat().st_size
            if _read_log_sizes.get(entry.path) == size:
                continue
            _dir_by_session_id.update(_session_dirs(Path(entry.path)))
            _read_log_sizes[entry.path] = size


def _session_dirs(log: Path) -> dict[str, Path]:
    """Session id -> folder of every launch in *log*; a line still being written is left out."""
    dirs: dict[str, Path] = {}
    for line in log.read_bytes().splitlines():
        try:
            session = json.loads(line)["session"]
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        dirs[session["id"]] = Path(session["dir"])
    return dirs


def _thread_ids(folder: Path, session_id: str) -> list[str]:
    try:
        threads = json.loads((folder / "thread.json").read_bytes())
    except FileNotFoundError:
        return []
    return threads.get(session_id, [])
