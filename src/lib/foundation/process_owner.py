"""What the programs a process starts inherit from it, the end of those it owns, and what `/proc` says of a process.

Owned programs are found by a mark in their environment, which their own children inherit. Outside Linux none is found.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import signal
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

OWNER_VARIABLE = "GIGACHAD_PROCESS_OWNER"
_PROC = Path("/proc")
# harness-bridge's allow-list for agents' shell commands.
_HANDED_ON_FILE = Path(__file__).parents[3] / "packages/harness-bridge/src/handedOnEnvironment.json"

# With these a user's program would reach the backend's database, in production the real one, and believe it is the backend.
BACKEND_ONLY_ENV = frozenset({
    "GIGACHAD_DATABASE_URL",
    "GIGACHAD_PREVIEW_DATABASE_URL",
    "POSTGRES_PASSWORD",
    "PGPASSWORD",
    "POSTGRES_USER",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "GIGACHAD_ENV",
    "GIGACHAD_DEV_USER",
    "GIGACHAD_JUPYTER_SOCKET",
    "GIGACHAD_PLUGINS_SOCKET",
    "C4_SERVICE_URL",
    "GIGACHAD_SESSION_OWNER_LOGIN",
    "GIGACHAD_ALLOWED_LOGINS",
    "GIGACHAD_PERF_INSTANCE",
    "VIRTUAL_ENV",  # the backend's .venv: uv and other tools would use it in the program's other repository
})


@dataclass(frozen=True)
class ProcessStat:
    """What `/proc/<pid>/stat` says of a process: `state` is its letter, `Z` for a zombie.

    `start_ticks` (clock ticks after boot) tells it from a later process with the same pid.
    """

    state: str
    parent_pid: int
    process_group: int
    start_ticks: int


def process_stat(pid: int) -> ProcessStat | None:
    """The `ProcessStat` of *pid*, None when there is no such process."""
    try:
        # A process name need not be UTF-8.
        stat = (_PROC / str(pid) / "stat").read_text(errors="replace")
    except OSError:
        return None
    # The name in parentheses may hold spaces and parentheses: the fields count from behind it, state being field 3.
    fields = stat[stat.rindex(")") + 2 :].split()
    return ProcessStat(
        state=fields[0], parent_pid=int(fields[1]), process_group=int(fields[2]), start_ticks=int(fields[19])
    )


def _identity(pid: int) -> str | None:
    """*pid* with its start time, which a reused pid never repeats."""
    stat = process_stat(pid)
    return None if stat is None else f"{pid}:{stat.start_ticks}"


def user_program_environment() -> dict[str, str]:
    """This process's environment without `BACKEND_ONLY_ENV` and without its virtualenv on PATH."""
    environment = {name: value for name, value in os.environ.items() if name not in BACKEND_ONLY_ENV}
    if "PATH" in environment:
        environment["PATH"] = _path_without_backend_virtualenv(environment["PATH"])
    return environment


def handed_on_environment() -> dict[str, str]:
    """The part of `user_program_environment` that agents' shell commands get: the listed variables, so no secrets."""
    allow_list = json.loads(_HANDED_ON_FILE.read_text())
    names = set(allow_list["names"])
    prefixes = tuple(allow_list["prefixes"])
    secret_like_name = re.compile(allow_list["secretLikeName"], re.IGNORECASE)
    git_config_key_name = re.compile(allow_list["gitConfigKeyName"])

    def is_handed_on(name: str) -> bool:
        if name in names or git_config_key_name.search(name):
            return True
        return name.startswith(prefixes) and not secret_like_name.search(name)

    return {name: value for name, value in user_program_environment().items() if is_handed_on(name)}


def _path_without_backend_virtualenv(path: str) -> str:
    # A program's bare `python` must not resolve to gigachad's.
    virtualenv_roots = {sys.prefix, os.environ.get("VIRTUAL_ENV", sys.prefix)}
    virtualenv_bins = {os.path.abspath(os.path.join(root, "bin")) for root in virtualenv_roots}
    entries = [entry for entry in path.split(os.pathsep) if os.path.abspath(entry) not in virtualenv_bins]
    return os.pathsep.join(entries)


def owned_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """*environment* for a child of this process, marked so that `stop_owned` and `reap_orphans` find it and its descendants."""
    return {**environment, OWNER_VARIABLE: _identity(os.getpid()) or str(os.getpid())}


def _owner(pid: int) -> str | None:
    """The owner *pid* was started with, None when it is unmarked or another user's."""
    try:
        environment = (_PROC / str(pid) / "environ").read_bytes()
    except OSError:
        return None
    prefix = f"{OWNER_VARIABLE}=".encode()
    for entry in environment.split(b"\0"):
        if entry.startswith(prefix):
            return entry[len(prefix) :].decode(errors="replace")
    return None


def _outlived(owner: str) -> bool:
    """Whether the process *owner* names has ended, False for a mark that names none."""
    pid, _, started = owner.partition(":")
    return pid.isdigit() and started.isdigit() and _identity(int(pid)) != owner


def _lineage() -> set[int]:
    """This process and its ancestors."""
    lineage: set[int] = set()
    pid = os.getpid()
    while pid > 0 and pid not in lineage:
        lineage.add(pid)
        stat = process_stat(pid)
        pid = stat.parent_pid if stat is not None else 0
    return lineage


def _kill_marked(doomed: Callable[[str], bool]) -> list[int]:
    """SIGKILL the processes whose mark *doomed* accepts, except this one and its ancestors, return their pids."""
    try:
        pids = [int(entry.name) for entry in _PROC.iterdir() if entry.name.isdigit()]
    except OSError:
        return []
    spared = _lineage()
    killed = []
    for pid in pids:
        if pid in spared:
            continue
        try:
            handle = os.pidfd_open(pid)  # pins the process: a pid reused after the check below is never signalled
        except OSError:
            continue
        try:
            owner = _owner(pid)
            if owner is not None and doomed(owner):
                with contextlib.suppress(ProcessLookupError):
                    signal.pidfd_send_signal(handle, signal.SIGKILL)
                    killed.append(pid)
        finally:
            os.close(handle)
    return killed


def stop_owned() -> list[int]:
    """SIGKILL what still runs of this process's marked children and their descendants, return their pids."""
    identity = _identity(os.getpid())
    return _kill_marked(lambda owner: owner == identity) if identity is not None else []


def reap_orphans() -> list[int]:
    """SIGKILL this user's marked processes whose owner no longer runs, return their pids."""
    return _kill_marked(_outlived)
