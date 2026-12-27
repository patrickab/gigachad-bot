"""What `sample.machine` says about the processes of a made-up /proc and factory home, read from the recorder's files."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
import fcntl
import json
import os
from pathlib import Path

import pytest

from backend.machine_samples import LOCK_NAME, MachineSampler
from lib.foundation import perf

TICK_MS = 1000 // os.sysconf("SC_CLK_TCK")
PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")
SESSION = "0d5d3c5e-0000-4000-8000-00000000000{}"
SYSTEMD, ENGINE, AGENT, GATES = 1, 10, 20, 30


@dataclass
class FakeProcess:
    arguments: str
    parent: int = SYSTEMD
    started: int = 100
    own_ticks: int = 0
    waited_ticks: int = 0
    bytes_moved: int = 0
    program: str = ""
    is_io_readable: bool = True


@dataclass
class Machine:
    """A made-up /proc, factory home and the sampler that reads them."""

    root: Path
    processes: dict[int, FakeProcess] = field(default_factory=dict)
    busy_ticks: int = 0

    def __post_init__(self) -> None:
        self.factory_home = self.root / "pi" / "factory"
        self.proc = self.root / "proc"
        self.block_devices = self.root / "block"
        (self.block_devices / "nvme0n1" / "device").mkdir(parents=True)
        (self.proc / "pressure").mkdir(parents=True)
        self.sampler = MachineSampler(self.proc, self.block_devices)

    def sample(self) -> None:
        """Read the machine as its processes are now."""
        for folder in self.proc.iterdir():
            if folder.name.isdecimal() and int(folder.name) not in self.processes:
                for file in folder.iterdir():
                    file.unlink()
                folder.rmdir()
        for pid, process in self.processes.items():
            self._write_process(pid, process)
        (self.proc / "stat").write_text(f"cpu {self.busy_ticks} 0 0 5000 700 0 0 0 0 0\ncpu0 0\ncpu1 0\n")
        (self.proc / "diskstats").write_text(
            f"259 0 nvme0n1 1 0 {self.busy_ticks} 0 1 0 {2 * self.busy_ticks} 0 0 0 0\n"
            f"253 0 dm-0 1 0 {self.busy_ticks} 0 1 0 {2 * self.busy_ticks} 0 0 0 0\n"
        )
        self.sampler.sample()

    def write_factory_record(self, path: str, content: object) -> None:
        file = self.factory_home / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(content))

    def _write_process(self, pid: int, process: FakeProcess) -> None:
        folder = self.proc / str(pid)
        folder.mkdir(exist_ok=True)
        fields = ["0"] * 50
        fields[0] = "S"
        fields[1] = str(process.parent)
        fields[11] = str(process.own_ticks)
        fields[13] = str(process.waited_ticks)
        fields[19] = str(process.started)
        fields[21] = "3"
        fields[45] = str(hash((pid, process.arguments)) & 0xFFFFFF | 1)
        program = process.program or Path(process.arguments.split(" ")[0]).name
        (folder / "stat").write_text(f"{pid} ({program}) {' '.join(fields)}\n")
        (folder / "cmdline").write_text("\0".join(process.arguments.split(" ")) + "\0")
        moved = process.bytes_moved
        (folder / "io").unlink(missing_ok=True)
        (folder / "io").write_text(
            f"rchar: {3 * moved}\nwchar: 0\nsyscr: 0\nsyscw: 0\nread_bytes: {moved}\nwrite_bytes: {2 * moved}\n"
            "cancelled_write_bytes: 0\n"
        )
        if not process.is_io_readable:
            (folder / "io").chmod(0)


def written_details(directory: Path) -> list[dict]:
    perf.stop_recording()
    lines = [line for path in directory.glob("raw/*/*.jsonl") for line in path.read_text().splitlines()]
    return [json.loads(line)["detail"] for line in lines]


def by_kind(detail: dict) -> dict[str, dict]:
    return {entry["kind"]: entry for entry in detail["kinds"]}


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Machine]:
    monkeypatch.setenv("GIGACHAD_PERF_DIR", str(tmp_path / "perf"))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi"))
    perf.start_recording("backend", "dev")
    made_up_machine = Machine(tmp_path)
    made_up_machine.processes[SYSTEMD] = FakeProcess("/sbin/init", parent=0, started=1, program="systemd")
    yield made_up_machine
    made_up_machine.sampler.close()
    perf.stop_recording()


@pytest.fixture
def details(tmp_path: Path) -> Callable[[], list[dict]]:
    """Reads what was recorded; recording ends with it."""
    return lambda: written_details(tmp_path / "perf")


FACTORY = "/home/a/.pi/agent/factory/releases/1/packages/agent-factory/src"
KIND_CASES = {
    "backend server": ("python /app/.venv/bin/uvicorn src.backend.server:app --workers 2", "outside", "backend"),
    "backend worker": ("python -c from_spawn", "backend", "backend"),
    "diagram service of a warm app": ("node --watch /slot/src/c4/server.ts", "outside", "backend"),
    "genai-host": ("bun src/server.ts", "genai_host", "genai_host"),
    "genai-host of a warm app": ("bun --cwd /slot/genai-host --watch src/server.ts", "outside", "genai_host"),
    "Pi service's keeper": ("/bin/bun src/engine/piService.ts", "outside", "pi_service"),
    "Pi service": ("/bin/bun /app/packages/harness-bridge/src/pi/service/main.ts {}", "outside", "pi_service"),
    "frontend": ("node /app/src/frontend/node_modules/.bin/next dev -p 2999", "outside", "frontend"),
    "agent": ("/opt/pi/pi --mode rpc", "pi_service", "agent"),
    "terminal agent": ("pi", "outside", "agent"),
    "agent's shell": ("bash -c factory/gates.sh", "agent", "agent_tools"),
    "agent's terminal": ("bun /app/genai-host/src/tools/process.ts --run", "outside", "agent_tools"),
    "below an agent's shell": ("rg factory/gates.sh", "agent_tools", "agent_tools"),
    "factory command": (f"bun {FACTORY}/cli.ts tasks.get", "backend", "factory_cli"),
    "installed factory command": ("bun /home/a/.local/bin/factory slot", "agent_tools", "factory_cli"),
    "agent call": (f"bun {FACTORY}/agents/agent-call.ts", "agent", "factory_cli"),
    "factory runner": (f"bun {FACTORY}/task/runner.ts 1", "outside", "factory"),
    "gates": ("bash factory/gates.sh lint", "agent_tools", "gates"),
    "git in gates": ("git diff", "gates", "gates"),
    "git": ("/usr/bin/git status", "backend", "git"),
    "docker": ("/usr/bin/dockerd -H fd://", "outside", "docker"),
    "git in a container": ("git fetch", "docker", "docker"),
    "browser": ("/home/a/.agent-browser/browsers/chrome-1/chrome --headless", "outside", "browser"),
    "browser of the user": ("/opt/google/chrome", "outside", "outside"),
    "file of the factory in an editor": (f"nvim {FACTORY}/cli.ts", "outside", "outside"),
}
PARENT_COMMANDS = {
    "backend": "bash /app/run-backend.sh",
    "genai_host": "bash /app/run-genai-host.sh",
    "pi_service": "bun src/engine/piService.ts",
    "agent": "pi",
    "agent_tools": "bash",
    "gates": "bash factory/gates.sh",
    "docker": "containerd-shim-runc-v2",
    "outside": "bash",
}


@pytest.mark.parametrize(("command", "parent_kind", "kind"), KIND_CASES.values(), ids=KIND_CASES)
def test_a_process_has_the_kind_of_its_command_or_else_of_its_parent(
    machine, details, command, parent_kind, kind
) -> None:
    machine.processes[2] = FakeProcess("pi")
    parent = 2 if parent_kind == "agent_tools" else SYSTEMD
    machine.processes[3] = FakeProcess(PARENT_COMMANDS[parent_kind], parent=parent)
    machine.sample()
    machine.processes[4] = FakeProcess(command, parent=3, own_ticks=7)
    machine.sample()

    used = {name: entry["cpu_ms"] for name, entry in by_kind(details()[0]).items() if entry["cpu_ms"]}
    assert used == {kind: 7 * TICK_MS}


def test_a_child_that_ended_counts_once_and_for_the_kind_that_waited_for_it(machine, details) -> None:
    machine.processes[GATES] = FakeProcess("bash factory/gates.sh")
    machine.processes[AGENT] = FakeProcess("pi")
    machine.processes[21] = FakeProcess("git fetch", parent=AGENT, own_ticks=50, waited_ticks=5, bytes_moved=1000)
    machine.sample()
    del machine.processes[21]
    machine.processes[AGENT] = FakeProcess("pi", own_ticks=2, waited_ticks=65, bytes_moved=1300)
    machine.sample()

    kinds = by_kind(details()[0])
    assert "git" not in kinds
    assert kinds["agent"]["cpu_ms"] == (2 + 10) * TICK_MS
    assert (kinds["agent"]["read_bytes"], kinds["agent"]["write_bytes"]) == (300, 600)
    assert kinds["agent"]["read_call_bytes"] == 900


@pytest.mark.parametrize("reaper", [AGENT, SYSTEMD], ids=["by the tree", "by the init process"])
def test_a_child_whose_parent_ended_too_counts_once(machine, details, reaper) -> None:
    machine.processes[AGENT] = FakeProcess("pi")
    machine.processes[21] = FakeProcess("bash", parent=AGENT, started=200, own_ticks=10)
    machine.processes[22] = FakeProcess("python3 a.py", parent=21, started=300, own_ticks=400)
    machine.sample()
    del machine.processes[21], machine.processes[22]
    machine.processes[AGENT].waited_ticks = 10
    machine.processes[reaper].waited_ticks += 403
    machine.sample()

    kinds = by_kind(details()[0])
    kind = "agent" if reaper == AGENT else "outside"
    assert {name: entry["cpu_ms"] for name, entry in kinds.items() if entry["cpu_ms"]} == {kind: 3 * TICK_MS}


def test_a_child_waited_for_only_after_the_next_reading_counts_once(machine, details) -> None:
    machine.processes[AGENT] = FakeProcess("pi")
    machine.processes[21] = FakeProcess("bash", parent=AGENT, own_ticks=400)
    machine.sample()
    del machine.processes[21]
    machine.sample()
    machine.processes[AGENT].waited_ticks = 401
    machine.sample()

    assert [by_kind(detail)["agent"]["cpu_ms"] for detail in details()] == [0, TICK_MS]


def test_a_child_its_living_parent_does_not_hold_yet_is_not_taken_from_further_up(machine, details) -> None:
    machine.processes[GATES] = FakeProcess("bash factory/gates.sh")
    machine.processes[AGENT] = FakeProcess("pi", parent=GATES)
    machine.processes[21] = FakeProcess("bash", parent=AGENT, own_ticks=400)
    machine.sample()
    del machine.processes[21]
    machine.processes[GATES].waited_ticks = 500
    machine.sample()
    machine.processes[AGENT].waited_ticks = 401
    machine.sample()

    used = [{name: entry["cpu_ms"] for name, entry in by_kind(detail).items()} for detail in details()]
    assert used == [{"outside": 0, "gates": 500 * TICK_MS}, {"outside": 0, "gates": TICK_MS}]


def test_a_reused_pid_starts_anew(machine, details) -> None:
    machine.processes[5] = FakeProcess("git fetch", own_ticks=500)
    machine.sample()
    machine.processes[5] = FakeProcess("bash factory/gates.sh", started=900, own_ticks=4)
    machine.sample()

    kinds = by_kind(details()[0])
    assert "git" not in kinds
    assert kinds["gates"]["cpu_ms"] == 4 * TICK_MS


def test_a_process_that_executes_another_program_changes_its_kind(machine, details) -> None:
    machine.processes[5] = FakeProcess("env bash factory/gates.sh")
    machine.sample()
    machine.processes[5] = FakeProcess("bash factory/gates.sh")
    machine.sample()

    assert "gates" in by_kind(details()[0])


def test_bytes_are_left_out_for_a_kind_whose_processes_may_not_be_read(machine, details) -> None:
    machine.processes[5] = FakeProcess("dockerd", is_io_readable=False)
    machine.processes[6] = FakeProcess("git fetch", bytes_moved=10)
    machine.sample()
    machine.processes[6].bytes_moved = 15
    machine.sample()

    kinds = by_kind(details()[0])
    assert kinds["docker"].keys() == {"kind", "processes", "cpu_ms", "rss_bytes"}
    assert kinds["git"]["read_bytes"] == 5


def test_agents_have_the_role_of_their_thread_record_or_are_supervisor_or_session(machine, details) -> None:
    coder, bound, delivering, plain = (SESSION.format(number) for number in range(1, 5))
    machine.write_factory_record(f"threads/{coder}.json", {"role": "coder"})
    machine.write_factory_record(f"supervisors/{coder}.json", {})
    machine.write_factory_record(f"supervisors/{bound}.json", {})
    machine.write_factory_record(f"engine-sessions/{delivering}.json", {"pid": 24, "start": "100"})
    machine.write_factory_record(f"engine-sessions/{SESSION.format(9)}.json", {"pid": 25, "start": "7"})
    machine.processes[ENGINE] = FakeProcess("bun src/engine/piService.ts")
    session_argument = "--mode rpc --session /sessions/--home-a--/2026-12-27T16-32-12-343Z_{}.jsonl"
    machine.processes[21] = FakeProcess(f"bwrap --unshare-user -- pi {session_argument.format(coder)}", parent=ENGINE)
    machine.processes[22] = FakeProcess(f"pi {session_argument.format(coder)}", parent=21, own_ticks=1)
    machine.processes[23] = FakeProcess(f"pi {session_argument.format(bound)}", parent=ENGINE)
    machine.processes[24] = FakeProcess("pi")
    machine.processes[25] = FakeProcess("pi")
    machine.processes[26] = FakeProcess(f"pi {session_argument.format(plain)}", parent=ENGINE)
    machine.sample()
    machine.processes[22].own_ticks = 6
    machine.sample()

    agents = details()[0]["agents"]
    assert sorted((agent["role"], agent.get("id")) for agent in agents if "id" in agent) == [
        ("coder", coder),
        ("session", plain),
        ("supervisor", bound),
        ("supervisor", delivering),
    ]
    assert [agent for agent in agents if "id" not in agent] == [
        {"role": "session", "cpu_ms": 0, "rss_bytes": 3 * PAGE_BYTES}
    ]
    assert [agent["cpu_ms"] for agent in agents if agent["role"] == "coder"] == [5 * TICK_MS]


def test_other_programs_are_named_without_path_or_arguments(machine, details) -> None:
    for pid in range(40, 47):
        machine.processes[pid] = FakeProcess(f"/home/alice/tool{pid % 6} --token secret")
    machine.sample()
    for pid in range(40, 47):
        machine.processes[pid].own_ticks = pid
    machine.sample()

    detail = details()[0]
    assert len(detail["busiest_outside"]) == 5
    assert detail["busiest_outside"][0] == {
        "program": "tool4",
        "processes": 2,
        "cpu_ms": (40 + 46) * TICK_MS,
        "rss_bytes": 2 * 3 * PAGE_BYTES,
    }
    assert "alice" not in json.dumps(detail)
    assert "secret" not in json.dumps(detail)


def test_the_machine_s_figures_are_those_of_the_interval_and_missing_ones_are_left_out(machine, details) -> None:
    machine.busy_ticks = 1000
    machine.sample()
    machine.busy_ticks = 1040
    machine.sample()

    detail = details()[0]
    assert (detail["cores"], detail["cpu_busy_ms"]) == (2, 40 * TICK_MS)
    assert (detail["disk_read_bytes"], detail["disk_write_bytes"]) == (40 * 512, 80 * 512)
    assert "cpu_stalled_share" not in detail
    assert "swap_used_bytes" not in detail


def test_while_another_process_holds_the_lock_nothing_is_written(machine, details, tmp_path) -> None:
    (tmp_path / "perf").mkdir(exist_ok=True)
    with (tmp_path / "perf" / LOCK_NAME).open("ab") as other_holder:
        fcntl.flock(other_holder, fcntl.LOCK_EX)
        machine.sample()
        machine.sample()
    machine.sample()
    machine.sample()

    assert len(details()) == 1


def test_while_recording_is_off_nothing_is_written_and_no_lock_is_taken(machine, tmp_path) -> None:
    perf.stop_recording()
    machine.sample()
    machine.sample()

    assert not (tmp_path / "perf").exists()
