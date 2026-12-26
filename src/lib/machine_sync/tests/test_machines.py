"""Choosing and reserving a machine (`lib.machine_sync.machines`) over scripted machine answers; no SSH."""

import asyncio
import json
import sys

from pydantic import ValidationError
import pytest

from lib.machine_sync import machines
from lib.machine_sync.machines import Machine, MachineUnreachable, NoRunner, RunnerRequest
from tests.shell import fake_command

GB = 1024 * 1024
GPUS = ("0, 11264, 11000, 3, GTX 1080 Ti", "1, 11264, 9000, [N/A], GTX 1080 Ti")


def answer(cores=8, load=0.0, memory_gb=32, gpus=(), sessions=(), missing=()):
    return "\n".join([
        f"cores {cores}", f"load {load}", f"memory_total {64 * GB}", f"memory_free {memory_gb * GB}",
        *(f"gpu {gpu}" for gpu in gpus), *(f"session 12.{name}\t(Detached)" for name in sessions),
        *(f"missing {tool}" for tool in missing),
    ])


async def no_tailnet():
    return None


@pytest.fixture
def network(tmp_path, monkeypatch):
    """Set the machines with their probe answers (an exception: unreachable); returns the reservations made."""
    monkeypatch.setenv("GIGACHAD_MACHINES_FILE", str(tmp_path / "gigachad" / "machines.json"))
    reserved, answers, lost = [], {}, set()

    async def run(machine, script, expected=(0,), *, outlives_backend=False):
        if "NAME=" in script:
            if machine.name in lost:
                return 75, ""
            reserved.append(machine.name)
            return 0, ""
        if isinstance(answers[machine.name], Exception):
            raise answers[machine.name]
        return 0, answers[machine.name]

    monkeypatch.setattr(machines, "_run", run)
    monkeypatch.setattr(machines, "_tailnet", no_tailnet)

    def build(**entries):
        listed = []
        for name, (probe, options) in entries.items():
            answers[name] = probe
            if options.pop("lost", False):
                lost.add(name)
            listed.append(Machine(**{"name": name, "ssh": name, "role": "host", "tasks": ["ci", "cpu", "gpu"], **options}))
        machines.save_machines(listed)
        return reserved

    return build


def request(task="cpu", **needs):
    return asyncio.run(machines.request_runner(RunnerRequest(task=task, **needs)))


def test_without_a_file_this_machine_is_the_only_one(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGACHAD_MACHINES_FILE", str(tmp_path / "none.json"))
    (machine,) = machines.load_machines()
    assert (machine.ssh, machine.role) == (None, "host")


@pytest.mark.parametrize("fields", [
    {"ssh": "cube", "role": "workhorse", "tasks": ["ci"]},
    {"ssh": None, "role": "workhorse", "tasks": ["cpu"]},
    {"ssh": "-oProxyCommand=evil", "role": "host", "tasks": []},
])
def test_refuses_a_machine_that_cannot_be_used(fields):
    with pytest.raises(ValidationError):
        Machine(name="cube", **fields)


def test_takes_the_machine_with_the_most_free_and_weighs_the_preference(network):
    network(busy=(answer(load=6), {}), free=(answer(), {}))
    assert request().machine == "free"
    network(busy=(answer(load=3), {"preference": "prefer"}), free=(answer(), {"preference": "less"}))
    assert request().machine == "busy"


def test_a_manual_machine_is_used_only_by_name(network):
    network(cube=(answer(), {"preference": "manual"}))
    with pytest.raises(NoRunner, match="Open when named: cube"):
        request()
    assert request(machine="cube").machine == "cube"


def test_tests_run_only_where_they_are_allowed(network):
    network(cube=(answer(cores=64), {"role": "workhorse", "tasks": ["cpu"]}), desk=(answer(), {}))
    assert request("ci").machine == "desk"


def test_a_gpu_job_gets_a_free_gpu_even_on_a_busy_cpu(network):
    network(cube=(answer(load=20, gpus=GPUS, sessions=["gigachad-gpu-c2-g0-0a1b2c3d"]), {}))
    runner = request("gpu", vram_gb=8)
    assert runner.gpu.index == 1
    assert "-g1-" in runner.session
    with pytest.raises(NoRunner, match="no GPU with enough free memory"):
        request("gpu", vram_gb=10)


def test_reserved_cores_are_taken_even_while_idle(network):
    network(cube=(answer(sessions=["gigachad-cpu-c6-gx-0a1b2c3d"]), {}))
    with pytest.raises(NoRunner, match=r"cube: 2.0 of 8 cores free"):
        request(cores=4)


def test_goes_on_to_the_next_machine_after_a_lost_race(network):
    reserved = network(first=(answer(cores=32), {"lost": True}), second=(answer(), {}))
    assert request().machine == "second"
    assert reserved == ["second"]


def test_a_refusal_names_every_reason(network):
    network(gone=(MachineUnreachable("Connection timed out"), {}), bare=(answer(missing=["tmux 3.2"]), {}), odd=("Darwin", {}))
    with pytest.raises(NoRunner, match=r"gone: Connection timed out; bare: needs tmux 3\.2; odd: its answer is unreadable"):
        request()


def tailnet_status(*peers, state="Running"):
    def entry(name, address, system="linux", user=1):
        return {"HostName": name, "DNSName": f"{address}.ts.net.", "OS": system, "UserID": user}
    return json.dumps({
        "BackendState": state, "Self": entry("desk", "desk"),
        "Peer": {str(index): entry(*peer) for index, peer in enumerate(peers)},
    }).encode()


@pytest.fixture
def tailnet(network, monkeypatch):
    async def read():
        status = tailnet_status(("desk", "desk-1"), ("cube", "cube"), ("phone", "phone", "android"), ("other", "other", "linux", 2))
        return machines._parse_tailnet(status)

    monkeypatch.setattr(machines, "_tailnet", read)
    return network


def test_lists_the_users_linux_machines_on_the_tailnet_without_a_task(tailnet):
    tailnet(desk=(answer(), {"ssh": None}), lab=(answer(), {"ssh": "me@cube"}), uni=(answer(), {"ssh": "uni"}))
    listed = asyncio.run(machines.known_machines())
    assert [(machine.name, machine.address, bool(machine.tasks)) for machine in listed] == [
        ("desk", "desk.ts.net", True), ("lab", "cube.ts.net", True), ("uni", None, True), ("desk", "desk-1.ts.net", False),
    ]


def test_names_the_machines_by_address_and_this_one_by_nothing(tailnet):
    tailnet(desk=(answer(), {"ssh": None}), lab=(answer(), {"ssh": "me@cube"}), uni=(answer(), {"ssh": "uni"}))
    assert asyncio.run(machines.host_names()) == {"": "desk", "cube.ts.net": "lab", "desk-1.ts.net": "desk"}

    machines.machines_file().write_text("[{}]")
    assert asyncio.run(machines.host_names()) == {}


def test_never_probes_a_machine_without_a_task(network):
    network(cube=(AssertionError("probed"), {"tasks": []}), desk=(answer(), {}))
    statuses = asyncio.run(machines.machine_statuses(machines.load_machines()))
    assert [status.id for status in statuses] == ["desk"]


def test_a_name_two_machines_have_needs_the_id(network):
    network(desk=(answer(), {"ssh": "a"}))
    (first,) = machines.load_machines()
    machines.save_machines([first, first.model_copy(update={"ssh": "b"})])
    with pytest.raises(NoRunner, match="Several machines are named desk: a, b"):
        request(machine="desk")
    assert request(machine="b").machine == "b"


def test_a_stopped_tailnet_lists_nothing():
    assert machines._parse_tailnet(tailnet_status(state="Stopped")) is None


def test_a_broken_gpu_driver_stops_only_gpu_jobs(network):
    network(cube=(answer(gpus=("Failed to initialize NVML: Driver/library version mismatch",)), {}))
    assert request().machine == "cube"
    with pytest.raises(NoRunner, match="version mismatch"):
        request("gpu")


def test_a_script_on_this_machine_gets_no_backend_secret(monkeypatch):
    monkeypatch.setenv("PGPASSWORD", "secret")
    monkeypatch.setenv("PATH", f"{sys.prefix}/bin:/usr/bin:/bin")
    here = Machine(name="here", role="host", tasks=["cpu"])
    _, output = asyncio.run(machines._run(here, 'echo "${PGPASSWORD:-none} $PATH"'))
    assert output == "none /usr/bin:/bin\n"


def test_a_reservation_on_this_machine_leaves_the_backends_unit(tmp_path, monkeypatch):
    fake_command(tmp_path, "systemd-run", 'echo "$*"\n')
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    here = Machine(name="here", role="host", tasks=["cpu"])
    _, output = asyncio.run(machines._run(here, "", outlives_backend=True))
    assert output == "--user --scope --quiet --collect bash -s\n"
