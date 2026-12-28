"""Finds the files and engine threads the factory recorded for an agent's session. Reads files: call it in a thread."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path

from lib.factory_client.factory_changes import factory_home

_dir_by_session_id: dict[str, Path] = {}
# The launch logs are append-only: one of the same size holds nothing new.
_read_log_sizes: dict[str, int] = {}


@dataclass(frozen=True)
class RecordedSession:
    own_file: Path | None  # None when the agent's role writes none, or not yet
    thread_ids: list[str]  # oldest first


def recorded_session(session_id: str) -> RecordedSession | None:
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
    """The session folder of every launch in *log*, by session id."""
    dirs: dict[str, Path] = {}
    for line in log.read_bytes().splitlines():
        try:
            session = json.loads(line)["session"]
        except (json.JSONDecodeError, UnicodeDecodeError):  # still being written
            continue
        dirs[session["id"]] = Path(session["dir"])
    return dirs


def _thread_ids(folder: Path, session_id: str) -> list[str]:
    try:
        threads = json.loads((folder / "thread.json").read_bytes())
    except FileNotFoundError:
        return []
    return threads.get(session_id, [])
