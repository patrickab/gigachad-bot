"""The machines whose compute this gigachad may use, their state, and the reservation of a place on one for a job.

Machines are reached over the user's own `ssh`. They need Linux with `flock` and `tmux` or `screen`, nothing of gigachad.
Those that run gigachad themselves are also asked over HTTPS for what they hold newer than this one.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import sys
from typing import TYPE_CHECKING, Annotated, Literal, Self

import httpx
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

from lib.foundation import background
from lib.foundation.atomic_write import write_atomically

if TYPE_CHECKING:
    from collections.abc import Callable

Task = Literal["ci", "cpu", "gpu"]
Preference = Literal["prefer", "normal", "less", "manual"]

IDLE_SECONDS = 900
_WEIGHTS: dict[Preference, int] = {"prefer": 100, "normal": 50, "less": 25, "manual": 0}
_CONNECT_SECONDS = 5
_SCRIPT_SECONDS = 15
_EXCHANGE_SECONDS = 30
_ANSWER_SECONDS = 10
_LOST_RACE = 75
# The backend's other variables hold database access and keys, which no job on this machine may inherit.
_INHERITED = (
    "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TZ", "TMPDIR", "SSH_AUTH_SOCK", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS",
)
_GPU_FIELDS = re.compile(r"(\d+), *(\d+), *(\d+), *([^,]+), *(.+)")
_BUSY_GPU_SHARE = 0.95
# No `ControlMaster` of our own: a master started here would keep the pipes open. One the user has open is reused.
_SSH = ("ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={_CONNECT_SECONDS}", "-o", "ControlMaster=no")
_SESSION = re.compile(r"\.gigachad-(?:ci|cpu|gpu)-c(\d+)-g(\d+|x)-[0-9a-f]{8}\b")

_SESSION_FUNCTIONS = (Path(__file__).resolve().parents[3] / "scripts" / "machine-sessions.sh").read_text()

_PROBE = _SESSION_FUNCTIONS + r"""
export LC_ALL=C
echo "cores $(nproc)"
echo "load $(cut -d' ' -f1 /proc/loadavg)"
awk '/^MemTotal:/ {print "memory_total", $2} /^MemAvailable:/ {print "memory_free", $2}' /proc/meminfo
has_tmux || command -v screen >/dev/null || echo "missing tmux 3.2"
command -v flock >/dev/null || echo "missing flock"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,memory.total,memory.free,utilization.gpu,name \
  --format=csv,noheader,nounits | sed 's/^/gpu /'
sessions | sed 's/^/session /'
exit 0
"""

# The lock's descriptor is closed for the session, which would otherwise hold the lock as long as it lives.
# Its variables are set per session: the tmux server keeps those it was started with for every later one.
_RESERVE = _SESSION_FUNCTIONS + r"""
export LC_ALL=C
exec 9>"/tmp/gigachad-reserve-$(id -u).lock" && flock -w 5 9 || exit 1
held=$(sessions | grep -oE '\.gigachad-(ci|cpu|gpu)-c[0-9]+-g([0-9]+|x)-')
cores=$(printf '%s\n' "$held" | sed -nE 's/.*-c([0-9]+)-.*/\1/p' | awk '{sum += $1} END {print sum + 0}')
[ $((cores + CORES)) -le "$(nproc)" ] || exit 75
set -- "TMOUT=$IDLE"
if [ "$GPU" != x ]; then
  printf '%s\n' "$held" | grep -q -- "-g$GPU-" && exit 75
  set -- "$@" CUDA_DEVICE_ORDER=PCI_BUS_ID "CUDA_VISIBLE_DEVICES=$GPU"
fi
if has_tmux; then
  own_tmux new-session -d -s "$NAME" "${@/#/-e}" bash -l 9>&-
else
  env "$@" screen -dmS "$NAME" bash -l 9>&-
fi
sleep 0.3
is_reserved "$NAME" || { echo "the session did not start" >&2; exit 1; }
"""


class MachinesFileInvalid(Exception):
    pass


class NoRunner(Exception):
    """No machine can take the task; the message says why for each."""


class MachineUnreachable(Exception):
    """The machine did not answer, or a script on it failed."""


class Machine(BaseModel):
    """A machine of the user. A `host` runs gigachad itself, a `workhorse` only takes jobs."""

    name: Annotated[str, Field(pattern=r"^\w[\w .-]{0,62}$")]
    ssh: Annotated[str, Field(pattern=r"^\w[\w.@-]*$")] | None = None
    """What follows `ssh` on the command line, None for the machine gigachad runs on."""
    address: str | None = None
    """Its name on the tailnet, None off it."""
    role: Literal["host", "workhorse"]
    tasks: list[Task]
    preference: Preference = "normal"

    @property
    def id(self) -> str:
        """Tells machines apart, since several may share a name."""
        return self.address or self.ssh or self.name

    @model_validator(mode="after")
    def _fits_its_role(self) -> Self:
        if self.role == "workhorse" and "ci" in self.tasks:
            raise ValueError(f"{self.name}: a workhorse runs no tests, only a host does")
        if self.role == "workhorse" and self.ssh is None:
            raise ValueError(f"{self.name}: a workhorse needs an SSH address")
        return self


class Gpu(BaseModel):
    index: int
    name: str
    memory_total_mb: int
    memory_free_mb: int
    busy_share: float
    reserved: bool


class MachineStatus(BaseModel):
    """What a machine reported just now; with a `problem` it takes no work and the rest is unknown or partial."""

    id: str
    problem: str | None = None
    cores: int = 0
    reserved_cores: int = 0
    free_cores: float = 0
    memory_total_mb: int = 0
    memory_free_mb: int = 0
    gpus: list[Gpu] = []
    gpu_problem: str | None = None
    """What `nvidia-smi` said instead of listing a GPU, e.g. after a driver update without a reboot."""
    reservations: int = 0


class RunnerRequest(BaseModel):
    """What a job needs. `machine` is an id or an unambiguous name, and the only way to one with preference `manual`."""

    task: Task
    cores: int = Field(default=1, ge=1)
    memory_gb: float = Field(default=0, ge=0)
    vram_gb: float = Field(default=0, ge=0)
    machine: str | None = None


class HostChoice(BaseModel):
    """A host the composer lists. `origin` is where its gigachad answers, None while it does not."""

    name: str
    address: str | None
    is_current: bool
    origin: str | None


class Runner(BaseModel):
    """A reserved place on a machine: the session to run the job in."""

    machine: str
    ssh: str | None
    session: str
    cores: int
    gpu: Gpu | None
    idle_seconds: int = IDLE_SECONDS


_MACHINES = TypeAdapter(list[Machine])


def machines_file() -> Path:
    configured = os.environ.get("GIGACHAD_MACHINES_FILE")
    return Path(configured) if configured else Path.home() / ".config" / "gigachad" / "machines.json"


def load_machines() -> list[Machine]:
    path = machines_file()
    try:
        return _MACHINES.validate_json(path.read_bytes())
    except FileNotFoundError:
        return [Machine(name=socket.gethostname(), role="host", tasks=["ci", "cpu", "gpu"])]
    except ValidationError as error:
        raise MachinesFileInvalid(f"{path}: {error}") from error


def save_machines(machines: list[Machine]) -> None:
    path = machines_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, _MACHINES.dump_json(machines, indent=2))


async def known_machines() -> list[Machine]:
    """The saved machines, then the user's other Linux machines on the tailnet, which have no task until the user allows one.

    A saved machine that left the tailnet is dropped, unless the tailnet cannot be read.
    """
    saved = await asyncio.to_thread(load_machines)
    tailnet = await _tailnet()
    if tailnet is None:
        return saved
    own_address, peers = tailnet
    machines = []
    for machine in saved:
        address = own_address if machine.ssh is None else machine.address or _tailnet_address(machine.ssh, peers)
        if machine.ssh is None or address is None or address in peers:
            machines.append(machine.model_copy(update={"address": address}))
    listed = {machine.address for machine in machines}
    return machines + [
        Machine(name=name, ssh=address, address=address, role="host", tasks=[])
        for address, name in peers.items() if address not in listed
    ]


async def host_choices() -> list[HostChoice]:
    """The hosts of the network, each asked now whether its gigachad answers."""
    hosts = [machine for machine in await known_machines() if machine.role == "host"]
    async with httpx.AsyncClient(timeout=_CONNECT_SECONDS) as client:
        origins = await asyncio.gather(*(_gigachad_origin(client, host.address) for host in hosts))
    return [
        HostChoice(name=host.name, address=host.address, is_current=host.ssh is None, origin=origin)
        for host, origin in zip(hosts, origins, strict=True)
    ]


async def machine_statuses(machines: list[Machine]) -> list[MachineStatus]:
    """The state of every machine that has a task; one that does not answer has a `problem`."""
    return await asyncio.gather(*(_status(machine) for machine in machines if machine.tasks))


async def request_runner(request: RunnerRequest) -> Runner:
    """Reserve a place on the best machine for *request*. Raises `NoRunner`."""
    allowed = [machine for machine in await known_machines() if request.task in machine.tasks]
    if request.machine is None:
        candidates = [machine for machine in allowed if machine.preference != "manual"]
    else:
        candidates = [machine for machine in allowed if machine.id == request.machine]
        candidates = candidates or [machine for machine in allowed if machine.name == request.machine]
        if len(candidates) > 1:
            raise NoRunner(f"Several machines are named {request.machine}: {', '.join(machine.id for machine in candidates)}")
    if not candidates:
        choice = f"The machine {request.machine}" if request.machine else "No machine"
        names = ", ".join(machine.id for machine in allowed) or "none"
        raise NoRunner(f"{choice} is not open for {request.task} tasks. Open when named: {names}")

    refusals: list[str] = []
    places: list[tuple[float, Machine, Gpu | None]] = []
    for machine, status in zip(candidates, await machine_statuses(candidates), strict=True):
        if refusal := _refusal(request, status):
            refusals.append(f"{machine.id}: {refusal}")
            continue
        weight = _WEIGHTS[machine.preference] or 1
        if request.task == "gpu":
            places += [(weight * gpu.memory_free_mb * (1 - gpu.busy_share), machine, gpu) for gpu in _free_gpus(request, status)]
        else:
            places.append((weight * status.free_cores * status.memory_free_mb / status.memory_total_mb, machine, None))

    for _, machine, gpu in sorted(places, key=lambda place: place[0], reverse=True):
        try:
            if session := await _reserve(machine, request, gpu):
                return Runner(machine=machine.id, ssh=machine.ssh, session=session, cores=request.cores, gpu=gpu)
            refusals.append(f"{machine.id}: taken by another request just now")
        except MachineUnreachable as error:
            refusals.append(f"{machine.id}: {error}")
    raise NoRunner("No machine can take this now. " + "; ".join(refusals))


def _refusal(request: RunnerRequest, status: MachineStatus) -> str | None:
    if status.problem:
        return status.problem
    # A GPU job hardly suffers from a busy CPU: only reserved cores keep it away.
    free_cores = status.cores - status.reserved_cores if request.task == "gpu" else status.free_cores
    if free_cores < request.cores:
        return f"{free_cores:.1f} of {status.cores} cores free"
    if status.memory_free_mb < request.memory_gb * 1024:
        return f"{status.memory_free_mb / 1024:.1f} GB memory free"
    if request.task == "gpu" and not _free_gpus(request, status):
        return "no GPU with enough free memory" if status.gpus else status.gpu_problem or "no GPU"
    return None


def _free_gpus(request: RunnerRequest, status: MachineStatus) -> list[Gpu]:
    return [
        gpu for gpu in status.gpus
        if not gpu.reserved and gpu.busy_share < _BUSY_GPU_SHARE and gpu.memory_free_mb >= request.vram_gb * 1024
    ]


async def _gigachad_origin(client: httpx.AsyncClient, address: str | None) -> str | None:
    if address is None:
        return None
    origin = f"https://{address}"
    try:
        answer = await client.get(f"{origin}/healthz")
        if not answer.is_success or answer.json() != {"status": "ok"}:
            return None
        # One that serves the API alone has no page to open.
        page = await client.get(f"{origin}/")
        return origin if page.is_success and "text/html" in page.headers.get("content-type", "") else None
    except (httpx.HTTPError, ValueError):
        return None


async def other_host_addresses() -> list[str]:
    """The tailnet addresses of the network's other hosts."""
    return (await host_addresses())[1]


async def host_addresses() -> tuple[str | None, list[str]]:
    """This host's tailnet address, None when it is no host of a network, and those of the others."""
    hosts = [machine for machine in await known_machines() if machine.role == "host" and machine.address is not None]
    own = next((host.address for host in hosts if host.ssh is None), None)
    return own, [host.address for host in hosts if host.ssh is not None and host.address is not None]


async def ask_host[Answer](
    client: httpx.AsyncClient,
    address: str,
    path: str,
    question: bytes,
    answer_type: TypeAdapter[Answer],
    failures: background.FailureLog,
) -> Answer | None:
    """What the host at *address* answers to the JSON *question*; None, noted in *failures*, without a valid answer."""
    try:
        response = await client.post(f"https://{address}{path}", content=question, headers={"Content-Type": "application/json"})
        response.raise_for_status()
        answer = answer_type.validate_json(response.content)
    # Only the kind of an error: its text could quote a secret from the answer
    except httpx.HTTPStatusError as error:
        failures.failed(address, f"status {error.response.status_code}")
        return None
    except (httpx.HTTPError, ValidationError) as error:
        failures.failed(address, type(error).__name__)
        return None
    failures.succeeded(address)
    return answer


async def exchange_forever[Answer](
    path: str,
    held: Callable[[], bytes],
    answer_type: TypeAdapter[Answer],
    take_over: Callable[[Answer], None],
    failures: background.FailureLog,
    failure_message: str,
) -> None:
    """Keep telling every other host what this one has *held*, and take over what it answers.

    *held* must name no secret: a machine may merely look like a host.
    """
    async with httpx.AsyncClient(timeout=_ANSWER_SECONDS) as client:

        async def exchange(address: str, question: bytes) -> None:
            newer = await ask_host(client, address, path, question, answer_type, failures)
            if newer is not None:
                await asyncio.to_thread(take_over, newer)

        async def look() -> None:
            hosts = await other_host_addresses()
            if hosts:
                question = await asyncio.to_thread(held)
                await asyncio.gather(*(exchange(address, question) for address in hosts))

        await background.repeat(look, _EXCHANGE_SECONDS, failure_message)


async def host_names() -> dict[str, str]:
    """The machines' names by tailnet address, this one by ''. No machine is contacted."""
    try:
        machines = await known_machines()
    except MachinesFileInvalid:
        return {}
    names = {"" if machine.ssh is None else machine.address: machine.name for machine in machines}
    return {address: name for address, name in names.items() if address is not None}


async def tailnet_login() -> str | None:
    """The user this machine belongs to on the tailnet, None without one."""
    output = await _tailnet_status()
    if output is None or _parse_tailnet(output) is None:
        return None
    status = json.loads(output)
    return status["User"][str(status["Self"]["UserID"])]["LoginName"]


async def _tailnet() -> tuple[str, dict[str, str]] | None:
    """This machine's address, and the name by address of the user's other Linux machines; None without a tailnet."""
    output = await _tailnet_status()
    return None if output is None else _parse_tailnet(output)


async def _tailnet_status() -> bytes | None:
    try:
        process = await asyncio.create_subprocess_exec(
            "tailscale", "status", "--json", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
    except FileNotFoundError:
        return None
    try:
        async with asyncio.timeout(_CONNECT_SECONDS):
            stdout, _ = await process.communicate()
    except TimeoutError:
        return None
    finally:
        if process.returncode is None:
            process.kill()
    return stdout if process.returncode == 0 else None


def _parse_tailnet(output: bytes) -> tuple[str, dict[str, str]] | None:
    status = json.loads(output)
    own = status.get("Self") or {}
    if status.get("BackendState") != "Running" or not own.get("DNSName"):
        return None
    peers = {
        peer["DNSName"].rstrip("."): peer["HostName"]
        for peer in (status.get("Peer") or {}).values()
        if peer["OS"] == "linux" and peer["UserID"] == own["UserID"] and peer["DNSName"]
    }
    return own["DNSName"].rstrip("."), peers


def _tailnet_address(ssh: str, peers: dict[str, str]) -> str | None:
    """The tailnet address *ssh* names in full or by its first label."""
    host = ssh.rpartition("@")[2]
    return next((address for address in peers if host in (address, address.partition(".")[0])), None)


async def _status(machine: Machine) -> MachineStatus:
    try:
        _, output = await _run(machine, _PROBE)
        return _parse_status(machine.id, output)
    except MachineUnreachable as error:
        return MachineStatus(id=machine.id, problem=str(error))
    except (KeyError, ValueError):
        return MachineStatus(id=machine.id, problem="its answer is unreadable, it needs Linux")


def _parse_status(machine_id: str, output: str) -> MachineStatus:
    facts: dict[str, list[str]] = {}
    for line in output.splitlines():
        key, _, value = line.partition(" ")
        facts.setdefault(key, []).append(value.strip())
    held = [found.groups() for line in facts.get("session", []) if (found := _SESSION.search(f"{line} "))]
    reserved_gpus = {gpu for _, gpu in held}
    cores = int(facts["cores"][0])
    reserved_cores = sum(int(count) for count, _ in held)
    gpus = []
    gpu_problem = None
    for line in facts.get("gpu", []):
        if not (fields := _GPU_FIELDS.fullmatch(line)):
            gpu_problem = gpu_problem or f"nvidia-smi: {line}"
            continue
        index, total, free, busy, label = fields.groups()
        # Some cards report no utilization ("[N/A]").
        busy_share = int(busy) / 100 if busy.isdigit() else 0
        gpus.append(Gpu(
            index=int(index), name=label, memory_total_mb=int(total), memory_free_mb=int(free),
            busy_share=busy_share, reserved=index in reserved_gpus,
        ))
    missing = facts.get("missing")
    return MachineStatus(
        id=machine_id,
        problem=f"needs {' and '.join(missing)}" if missing else None,
        cores=cores,
        reserved_cores=reserved_cores,
        # A running job counts in the load and in its reservation: the larger one holds.
        free_cores=max(0, cores - max(float(facts["load"][0]), reserved_cores)),
        memory_total_mb=int(facts["memory_total"][0]) // 1024,
        memory_free_mb=int(facts["memory_free"][0]) // 1024,
        gpus=gpus,
        gpu_problem=gpu_problem,
        reservations=len(held),
    )


async def _reserve(machine: Machine, request: RunnerRequest, gpu: Gpu | None) -> str | None:
    """The name of the new session, None when another request took the place since the probe."""
    slot = "x" if gpu is None else str(gpu.index)
    session = f"gigachad-{request.task}-c{request.cores}-g{slot}-{secrets.token_hex(4)}"
    settings = f"NAME={session} CORES={request.cores} GPU={slot} IDLE={IDLE_SECONDS}\n"
    status, _ = await _run(machine, settings + _RESERVE, expected=(0, _LOST_RACE), outlives_backend=True)
    return None if status == _LOST_RACE else session


def _local_environment() -> dict[str, str]:
    """The backend's environment without its settings and secrets, and `PATH` without its own packages' programs."""
    own_programs = str(Path(sys.prefix) / "bin")
    path = [folder for folder in os.environ.get("PATH", os.defpath).split(os.pathsep) if folder != own_programs]
    inherited = {name: value for name, value in os.environ.items() if name in _INHERITED or name.startswith("LC_")}
    return {**inherited, "PATH": os.pathsep.join(path)}


async def _run(
    machine: Machine, script: str, expected: tuple[int, ...] = (0,), *, outlives_backend: bool = False
) -> tuple[int, str]:
    """Run *script* in bash on *machine*: its exit status and output. Raises `MachineUnreachable`.

    With *outlives_backend* what it leaves running on this machine survives a restart of the backend.
    """
    environment = None
    if machine.ssh is None:
        command = ("bash", "-s")
        environment = _local_environment()
        if outlives_backend and "XDG_RUNTIME_DIR" in environment and shutil.which("systemd-run"):
            command = ("systemd-run", "--user", "--scope", "--quiet", "--collect", *command)
    else:
        command = (*_SSH, "--", machine.ssh, "bash -s")
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=environment
    )
    try:
        async with asyncio.timeout(_SCRIPT_SECONDS):
            stdout, stderr = await process.communicate(script.encode())
    except TimeoutError:
        raise MachineUnreachable(f"no answer within {_SCRIPT_SECONDS} s") from None
    finally:
        if process.returncode is None:
            process.kill()
    if process.returncode not in expected:
        lines = stderr.decode(errors="replace").strip().splitlines()
        raise MachineUnreachable(lines[-1] if lines else f"exit status {process.returncode}")
    return process.returncode, stdout.decode(errors="replace")


if __name__ == "__main__":
    if sys.argv[1:] != ["hosts"]:
        sys.exit("usage: python -m lib.machine_sync.machines hosts")
    for host_address in asyncio.run(other_host_addresses()):
        print(host_address)
