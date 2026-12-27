"""Records about every 10 s what the whole machine was doing, so that a slow record can be explained by its moment.

- Provides the area `sample.machine` (contract moment-records): load, pressure, memory, disk, the processes by kind, the
  busiest other programs and the Pi agents. Works with `lib.foundation.perf`; `backend.server` starts `sample_forever`
- One backend process per machine samples: the holder of a lock file, which the kernel frees when that process ends
- Reads `/proc`, `/sys/block` and the factory's records about its sessions. A command line, path or argument is only
  matched, never recorded; a figure that cannot be read is left out
- A parent's counters take in those of a child it waited for, including what was counted while the child lived. `_charge`
  takes that part out again. Processes are read oldest first, so a parent is read before its child: a child that ends
  during the pass is then missing before its parent's counters hold it, and is taken out one sample later
- What a process is gets decided once per program it executes: its command line is not read again
"""

import asyncio
from collections import defaultdict
from collections.abc import Iterable, Mapping
import fcntl
import json
import math
import os
from pathlib import Path
import re
from time import monotonic
from typing import IO, Literal, NamedTuple

from lib.factory_client.factory_changes import factory_home
from lib.foundation.background import repeat
from lib.foundation.perf import DetailValue, data_dir, is_recording, record

SAMPLE_INTERVAL_SECONDS = 10
LOCK_NAME = "machine-sample.lock"
MAX_BUSIEST_OUTSIDE = 5

TICK_MS = 1000 / os.sysconf("SC_CLK_TCK")
PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")
SECTOR_BYTES = 512  # the unit of /proc/diskstats, whatever the disk's own is
KERNEL_THREAD_FLAG = 0x00200000

Kind = Literal[
    "backend",
    "genai_host",
    "pi_service",
    "frontend",
    "agent",
    "agent_tools",
    "factory_cli",
    "factory",
    "gates",
    "git",
    "docker",
    "browser",
    "outside",
]

# Whatever runs below these belongs to them, also what another kind names.
_KINDS_OF_WHOLE_TREES: tuple[Kind, ...] = ("gates", "docker")
_INTERPRETER = re.compile(r"bash|sh|bun|node|python[\d.]*")
_BACKEND_APP = re.compile(r"(src\.)?backend\.(server|jupyter_service|plugin_service|preview_gate):app")
_FACTORY_SOURCES = ("packages/agent-factory/", "/factory/releases/current/")
# By the end of the script's path. The servers of a warm app copy have no launcher above them, so they stand here too.
_KIND_OF_SCRIPT: dict[str, Kind] = {
    "run-backend.sh": "backend",
    "run-preview-gate.sh": "backend",
    "src/c4/server.ts": "backend",
    "run-genai-host.sh": "genai_host",
    "genai-host/src/server.ts": "genai_host",
    "src/engine/piService.ts": "pi_service",  # starts and keeps the service below
    "harness-bridge/src/pi/service/main.ts": "pi_service",
    "run-frontend.sh": "frontend",
    "genai-host/src/tools/process.ts": "agent_tools",  # an agent's `terminal` tool, below the tmux server
    "factory/gates.sh": "gates",
    "bin/factory": "factory_cli",  # the installed link to cli.ts
    "agent-browser.js": "browser",
}
_DOCKER_PROGRAM = re.compile(r"docker.*|containerd.*|runc|rootlesskit|slirp4netns")
_SESSION_ID = re.compile(r"([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})(?:\.jsonl)?$")


class _Transferred(NamedTuple):
    """Bytes a process and the children it waited for have moved: from and to the disk, and by read calls."""

    read: int
    written: int
    read_by_calls: int


class _Process(NamedTuple):
    """One process at one moment. Its counters run since its start."""

    pid: int
    started_ticks: int
    program: str
    parent_pid: int
    is_kernel_thread: bool
    arguments_address: int
    own_ticks: int
    waited_ticks: int
    memory_bytes: int
    transferred: _Transferred | None

    @property
    def total_ticks(self) -> int:
        return self.own_ticks + self.waited_ticks

    @property
    def image(self) -> tuple[int, int | str]:
        """Changes with a reused pid and when the process executes another program. Another user's has no address."""
        return self.started_ticks, self.arguments_address or self.program

    def is_same_process(self, other: "_Process | None") -> bool:
        return other is not None and self.started_ticks == other.started_ticks


class _Role(NamedTuple):
    """What a process is: its kind, and for a Pi agent the session its command line names."""

    image: tuple[int, int | str]
    kind: Kind
    is_agent: bool = False
    session_id: str | None = None


class _Usage:
    """What a process used during an interval, with the children it waited for."""

    def __init__(self, process: _Process, before: _Process | None) -> None:
        self.waited_ticks = process.waited_ticks - (before.waited_ticks if before else 0)
        self.ticks = process.total_ticks - (before.total_ticks if before else 0)
        self.transferred = _transferred_since(process, before)

    def contains(self, ended: _Process) -> bool:
        if self.waited_ticks < ended.total_ticks:
            return False
        if self.transferred is None or ended.transferred is None:
            return True
        return all(own >= counted for own, counted in zip(self.transferred, ended.transferred, strict=True))

    def take_out(self, ended: _Process) -> None:
        self.waited_ticks -= ended.total_ticks
        self.ticks -= ended.total_ticks
        if self.transferred is not None and ended.transferred is not None:
            self.transferred = _difference(self.transferred, ended.transferred)


class _Reading(NamedTuple):
    taken_seconds: float
    counters: dict[str, float]
    processes: dict[int, _Process]
    ended_uncounted: list[_Process]


async def sample_forever() -> None:
    """Sample the machine regularly, or stand by while another process does."""
    sampler = MachineSampler()
    try:
        await repeat(
            lambda: asyncio.to_thread(sampler.sample), SAMPLE_INTERVAL_SECONDS, "Sampling the machine's state failed"
        )
    finally:
        sampler.close()


class MachineSampler:
    """Compares each reading of the machine with the one before and records the difference."""

    def __init__(self, proc: Path = Path("/proc"), block_devices: Path = Path("/sys/block")) -> None:
        self._proc = proc
        self._block_devices = block_devices
        self._lock_file: IO[bytes] | None = None
        self._previous: _Reading | None = None
        self._roles: dict[int, _Role] = {}
        self._thread_roles: dict[str, str] = {}

    def sample(self) -> None:
        """Record the interval since the last call; the first call has none and only reads."""
        if not is_recording() or not self._holds_lock():
            return
        previous = self._previous
        counters = _read_counters(self._proc, self._block_devices)
        taken_seconds = monotonic()
        processes = _read_processes(self._proc, previous.processes if previous else {})
        self._roles = _assign_roles(self._proc, processes, self._roles)
        if previous is None:
            self._previous = _Reading(taken_seconds, counters, processes, [])
            return

        usages, ended_uncounted = _charge(previous, processes)
        self._previous = _Reading(taken_seconds, counters, processes, ended_uncounted)
        interval_ms = (taken_seconds - previous.taken_seconds) * 1000
        detail: dict[str, DetailValue] = {
            "interval_ms": round(interval_ms),
            **_read_levels(self._proc),
            **_changes(previous.counters, counters, interval_ms),
            "kinds": _describe_kinds(processes, usages, self._roles),
            "busiest_outside": _describe_busiest_outside(processes, usages, self._roles),
            "agents": self._describe_agents(processes, usages),
        }
        record("sample.machine", "machine", detail=detail)

    def close(self) -> None:
        """Let another process sample."""
        if self._lock_file is not None:
            self._lock_file.close()
            self._lock_file = None

    def _holds_lock(self) -> bool:
        if self._lock_file is not None:
            return True
        data_dir().mkdir(parents=True, exist_ok=True)
        lock_file = (data_dir() / LOCK_NAME).open("ab")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_file.close()
            return False
        self._lock_file = lock_file
        return True

    def _describe_agents(self, processes: Mapping[int, _Process], usages: Mapping[int, _Usage]) -> list[DetailValue]:
        agents = [process for pid, process in processes.items() if self._roles[pid].is_agent]
        if not agents:
            return []
        sessions_by_process = _read_delivering_sessions(factory_home())
        entries: list[DetailValue] = []
        for process in agents:
            delivering_session = sessions_by_process.get((process.pid, process.started_ticks))
            session_id = self._roles[process.pid].session_id or delivering_session
            entry: dict[str, DetailValue] = {
                "role": "supervisor" if delivering_session else "session",
                "cpu_ms": _milliseconds(usages[process.pid].ticks),
                "rss_bytes": process.memory_bytes,
            }
            if session_id:
                entry["id"] = session_id
                entry["role"] = self._session_role(session_id) or entry["role"]
            entries.append(entry)
        return entries

    def _session_role(self, session_id: str) -> str | None:
        """The role the factory's records give a session. A thread's never changes, so its large record is read once."""
        if known_role := self._thread_roles.get(session_id):
            return known_role
        home = factory_home()
        thread_role = _read_json_object(home / "threads" / f"{session_id}.json").get("role")
        if isinstance(thread_role, str):
            self._thread_roles[session_id] = thread_role
            return thread_role
        is_supervisor = any(
            (home / folder / f"{session_id}.json").exists() for folder in ("engine-sessions", "supervisors")
        )
        return "supervisor" if is_supervisor else None


def _read_processes(proc: Path, known: Mapping[int, _Process]) -> dict[int, _Process]:
    """All processes, those known from the last reading first and by age: see the module's docstring."""

    def age_order(pid: int) -> tuple[float, int]:
        return (known[pid].started_ticks if pid in known else math.inf), pid

    pids = sorted((int(name) for name in os.listdir(proc) if name.isdecimal()), key=age_order)
    readings = (_read_process(proc, pid) for pid in pids)
    return {process.pid: process for process in readings if process is not None}


def _read_process(proc: Path, pid: int) -> _Process | None:
    """The process, None when it has ended."""
    folder = f"{proc}/{pid}"
    try:
        stat = _read(f"{folder}/stat")
    except (FileNotFoundError, ProcessLookupError):
        return None
    # The name stands in parentheses and may hold any character. A field's number in proc(5) is its index here plus 3.
    name_start, name_end = stat.index(b"("), stat.rindex(b")")
    fields = stat[name_end + 2 :].split()
    is_kernel_thread = bool(int(fields[6]) & KERNEL_THREAD_FLAG)
    return _Process(
        pid=pid,
        started_ticks=int(fields[19]),
        program=stat[name_start + 1 : name_end].decode(errors="replace"),
        parent_pid=int(fields[1]),
        is_kernel_thread=is_kernel_thread,
        arguments_address=int(fields[45]),
        own_ticks=int(fields[11]) + int(fields[12]),
        waited_ticks=int(fields[13]) + int(fields[14]),
        memory_bytes=int(fields[21]) * PAGE_BYTES,
        transferred=None if is_kernel_thread else _read_transferred(folder),
    )


def _read_transferred(folder: str) -> _Transferred | None:
    try:
        values = _read(f"{folder}/io").split()
    except OSError:  # another user's process, or one that just ended
        return None
    counters = dict(zip(values[::2], values[1::2], strict=True))
    return _Transferred(int(counters[b"read_bytes:"]), int(counters[b"write_bytes:"]), int(counters[b"rchar:"]))


def _read(path: str) -> bytes:
    with open(path, "rb", buffering=0) as file:
        return file.read()


def _charge(previous: _Reading, processes: Mapping[int, _Process]) -> tuple[dict[int, _Usage], list[_Process]]:
    """What each process used since *previous*, and the ended processes that no parent's counters hold yet.

    An ended process is taken out of its parent, which waited for it, or, when that ended too, of its closest living
    ancestor whose counters can hold it. One that none can hold yet is tried once more at the next reading.
    """
    usages: dict[int, _Usage] = {}
    for pid, process in processes.items():
        before = previous.processes.get(pid)
        usages[pid] = _Usage(process, before if process.is_same_process(before) else None)

    newly_ended = [
        process for pid, process in previous.processes.items() if not process.is_same_process(processes.get(pid))
    ]
    ended = sorted([*previous.ended_uncounted, *newly_ended], key=lambda process: process.started_ticks)
    ended_by_pid = {process.pid: process for process in ended}
    uncounted: set[int] = set()
    for process in ended:
        ancestors = _living_ancestors(process, processes, ended_by_pid)
        reaper = next((ancestor for ancestor in ancestors if usages[ancestor.pid].contains(process)), None)
        if reaper is None:
            uncounted.add(process.pid)
        else:
            usages[reaper.pid].take_out(process)
    return usages, [process for process in newly_ended if process.pid in uncounted]


def _living_ancestors(
    process: _Process, processes: Mapping[int, _Process], ended: Mapping[int, _Process]
) -> Iterable[_Process]:
    """The ancestors of an ended process that can have waited for it, closest first.

    While its parent runs, only that one can.
    """
    child = process
    while True:
        living = processes.get(child.parent_pid)
        is_parent_alive = living is not None and living.started_ticks <= child.started_ticks
        parent = living if is_parent_alive else ended.get(child.parent_pid)
        if parent is None or parent.started_ticks > child.started_ticks or parent.pid == child.pid:
            return
        if is_parent_alive:
            yield parent
            if child is process:
                return
        child = parent


def _transferred_since(process: _Process, before: _Process | None) -> _Transferred | None:
    if process.transferred is None or before is None:
        return process.transferred
    if before.transferred is None:
        return None
    return _difference(process.transferred, before.transferred)


def _difference(later: _Transferred, earlier: _Transferred) -> _Transferred:
    return _Transferred(
        later.read - earlier.read, later.written - earlier.written, later.read_by_calls - earlier.read_by_calls
    )


def _assign_roles(proc: Path, processes: Mapping[int, _Process], known: Mapping[int, _Role]) -> dict[int, _Role]:
    """Every process's role: the known one while it runs the same program, so also after its parent ended."""
    roles: dict[int, _Role] = {}

    def role_of(process: _Process) -> _Role:
        role = roles.get(process.pid) or known.get(process.pid)
        if role is None or role.image != process.image:
            parent = processes.get(process.parent_pid)
            has_parent = parent is not None and parent.started_ticks <= process.started_ticks
            role = _determine_role(proc, process, parent, role_of(parent).kind) if has_parent else None
            role = role or _determine_role(proc, process, None, "outside")
        roles[process.pid] = role
        return role

    for process in processes.values():
        role_of(process)
    return roles


def _determine_role(proc: Path, process: _Process, parent: _Process | None, parent_kind: Kind) -> _Role:
    if process.is_kernel_thread:
        return _Role(process.image, "outside")
    if parent_kind in _KINDS_OF_WHOLE_TREES:
        return _Role(process.image, parent_kind)
    inherited_kind: Kind = "agent_tools" if parent_kind == "agent" else parent_kind
    has_executed = parent is None or not process.arguments_address or process.arguments_address != parent.arguments_address
    if not has_executed:  # a fresh fork still shows its parent's command line
        return _Role(process.image, inherited_kind)

    arguments = _read_arguments(proc, process.pid)
    named_kind = _named_kind(process.program, arguments)
    is_sandbox = Path(arguments[0]).name == "bwrap" if arguments else False
    if named_kind != "agent" or is_sandbox:
        return _Role(process.image, named_kind or inherited_kind)
    return _Role(process.image, "agent", is_agent=True, session_id=_session_id(arguments))


def _read_arguments(proc: Path, pid: int) -> list[str]:
    """The command line, empty when the process ended meanwhile or is a zombie."""
    try:
        command_line = _read(f"{proc}/{pid}/cmdline")
    except OSError:
        return []
    return command_line.decode(errors="replace").rstrip("\0").split("\0") if command_line else []


def _named_kind(program: str, arguments: list[str]) -> Kind | None:
    """The kind a process has by its own command, None when that says nothing."""
    executable = arguments[0] if arguments else program
    name = Path(executable).name
    is_sandboxed_agent = name == "bwrap" and "pi" in arguments
    if name == "pi" or program == "pi" or is_sandboxed_agent:
        return "agent"
    if name == "git" or name.startswith("git-"):
        return "git"
    if _DOCKER_PROGRAM.fullmatch(name):
        return "docker"
    if name.startswith("agent-browser") or "/.agent-browser/" in executable:
        return "browser"
    if any(_BACKEND_APP.fullmatch(argument) for argument in arguments):
        return "backend"
    return _script_kind(_script(name, arguments), arguments)


def _script(interpreter: str, arguments: list[str]) -> str:
    """The file an interpreter runs, empty for another program or for code given as an argument."""
    if not _INTERPRETER.fullmatch(interpreter):
        return ""
    folder = ""
    remaining = iter(arguments[1:])
    for argument in remaining:
        if argument in ("-c", "-lc", "-m", "-e"):
            return ""
        if argument == "--cwd":
            folder = next(remaining, "")
        elif not argument.startswith("-") and argument != "run":
            return str(Path(folder, argument))
    return ""


def _script_kind(script: str, arguments: list[str]) -> Kind | None:
    if any(source in script for source in _FACTORY_SOURCES):
        is_command = script.endswith(("/src/cli.ts", "/agent-call.ts"))
        return "factory_cli" if is_command else "factory"
    if script.endswith("src/frontend/node_modules/.bin/next") and "dev" in arguments:
        return "frontend"
    return next((kind for path_end, kind in _KIND_OF_SCRIPT.items() if f"/{script}".endswith(f"/{path_end}")), None)


def _session_id(arguments: list[str]) -> str | None:
    if "--session" not in arguments[:-1]:
        return None
    found = _SESSION_ID.search(arguments[arguments.index("--session") + 1])
    return found[1] if found else None


def _describe_kinds(
    processes: Mapping[int, _Process], usages: Mapping[int, _Usage], roles: Mapping[int, _Role]
) -> list[DetailValue]:
    """One entry per kind that has a process."""
    pids_by_kind: defaultdict[Kind, list[int]] = defaultdict(list)
    for pid in processes:
        pids_by_kind[roles[pid].kind].append(pid)
    entries: list[DetailValue] = []
    for kind, pids in pids_by_kind.items():
        entry: dict[str, DetailValue] = {"kind": kind, **_sum_up(pids, processes, usages)}
        transferred = [moved for pid in pids if (moved := usages[pid].transferred) is not None]
        if transferred:
            entry["read_bytes"] = sum(moved.read for moved in transferred)
            entry["write_bytes"] = sum(moved.written for moved in transferred)
            entry["read_call_bytes"] = sum(moved.read_by_calls for moved in transferred)
        entries.append(entry)
    return entries


def _describe_busiest_outside(
    processes: Mapping[int, _Process], usages: Mapping[int, _Usage], roles: Mapping[int, _Role]
) -> list[DetailValue]:
    pids_by_program: defaultdict[str, list[int]] = defaultdict(list)
    for pid, process in processes.items():
        if roles[pid].kind == "outside":
            # A kernel worker's name goes on with its number and current work: `kworker/3:1-events`.
            program = process.program.partition("/")[0] if process.is_kernel_thread else process.program
            pids_by_program[program].append(pid)

    def used_ticks(program: str) -> int:
        return sum(usages[pid].ticks for pid in pids_by_program[program])

    busiest = sorted(pids_by_program, key=used_ticks, reverse=True)[:MAX_BUSIEST_OUTSIDE]
    return [{"program": program, **_sum_up(pids_by_program[program], processes, usages)} for program in busiest]


def _sum_up(pids: list[int], processes: Mapping[int, _Process], usages: Mapping[int, _Usage]) -> dict[str, int]:
    return {
        "processes": len(pids),
        "cpu_ms": _milliseconds(sum(usages[pid].ticks for pid in pids)),
        "rss_bytes": sum(processes[pid].memory_bytes for pid in pids),
    }


def _milliseconds(ticks: int) -> int:
    return round(ticks * TICK_MS)


def _read_delivering_sessions(home: Path) -> dict[tuple[int, int], str]:
    """The sessions whose own process, given as pid and start, delivers their factory notices. Old records stay behind."""
    sessions: dict[tuple[int, int], str] = {}
    for path in (home / "engine-sessions").glob("*.json"):
        delivery = _read_json_object(path)
        pid, started = delivery.get("pid"), delivery.get("start")
        if isinstance(pid, int) and isinstance(started, str) and started.isdecimal():
            sessions[pid, int(started)] = path.stem
    return sessions


def _read_json_object(path: Path) -> dict[str, object]:
    """The file's object, empty when it is missing or holds none."""
    try:
        content = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}
    return content if isinstance(content, dict) else {}


def _read_levels(proc: Path) -> dict[str, DetailValue]:
    """The figures that are a state, not a sum over the interval."""
    levels: dict[str, DetailValue] = {}
    if cores := sum(re.fullmatch(r"cpu\d+", name) is not None for name in _read_table(proc / "stat")):
        levels["cores"] = cores
    if load := _read_lines(proc / "loadavg"):
        levels["load_1m"] = float(load[0][0])
    memory_bytes = {name: int(values[0]) * 1024 for name, values in _read_table(proc / "meminfo").items()}
    if "MemTotal:" in memory_bytes:
        levels["memory_total_bytes"] = memory_bytes["MemTotal:"]
    if "MemAvailable:" in memory_bytes:
        levels["memory_available_bytes"] = memory_bytes["MemAvailable:"]
    if "SwapTotal:" in memory_bytes and "SwapFree:" in memory_bytes:
        levels["swap_used_bytes"] = memory_bytes["SwapTotal:"] - memory_bytes["SwapFree:"]
    return levels


def _read_counters(proc: Path, block_devices: Path) -> dict[str, float]:
    """The machine's running counters by the figure they make. A share's is the time stalled in ms."""
    counters: dict[str, float] = {}
    if processor_ticks := _read_table(proc / "stat").get("cpu"):
        user, nice, system, _idle, _waiting_for_disk, interrupt, soft_interrupt, stolen = map(int, processor_ticks[:8])
        counters["cpu_busy_ms"] = (user + nice + system + interrupt + soft_interrupt + stolen) * TICK_MS
    for resource in ("cpu", "memory", "io"):
        if some_stalled := _read_table(proc / "pressure" / resource).get("some"):
            counters[f"{resource}_stalled_share"] = int(some_stalled[-1].removeprefix("total=")) / 1000
    pages = _read_table(proc / "vmstat")
    if "pswpin" in pages and "pswpout" in pages:
        counters["swap_in_bytes"] = int(pages["pswpin"][0]) * PAGE_BYTES
        counters["swap_out_bytes"] = int(pages["pswpout"][0]) * PAGE_BYTES
    # Only a physical disk has a `device`: partitions, encrypted volumes and compressed swap would count bytes again.
    disks = [fields for fields in _read_lines(proc / "diskstats") if (block_devices / fields[2] / "device").exists()]
    if disks:
        counters["disk_read_bytes"] = sum(int(fields[5]) for fields in disks) * SECTOR_BYTES
        counters["disk_write_bytes"] = sum(int(fields[9]) for fields in disks) * SECTOR_BYTES
    return counters


def _changes(before: Mapping[str, float], now: Mapping[str, float], interval_ms: float) -> dict[str, DetailValue]:
    changes: dict[str, DetailValue] = {}
    for name, count in now.items():
        if name not in before:
            continue
        change = count - before[name]
        changes[name] = min(1.0, round(change / interval_ms, 4)) if name.endswith("_share") else round(change)
    return changes


def _read_table(path: Path) -> dict[str, list[str]]:
    """The values of each line by its first word."""
    return {fields[0]: fields[1:] for fields in _read_lines(path)}


def _read_lines(path: Path) -> list[list[str]]:
    """The words of each line, none when this kernel does not offer the file."""
    try:
        return [line.split() for line in path.read_text().splitlines()]
    except OSError:
        return []
