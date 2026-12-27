"""A factory task's preview starts from its workspace's `factory.yaml`, reads `ready` or `failed`, and stops clean.

- The task's code is a branch of a throwaway git repository whose checkout stays on `main`, the
  preview process a small file server or a shell line
- State goes to a scratch `XDG_STATE_HOME`, ports come from a few free ones instead of 8100-8199, and whatever a test
  leaves running is stopped after it
- The database tests need the test database (`POSTGRES_TEST_DATABASE_URL`), without one they skip; the routes find
  the task on a fake `lib.factory_client.factory_cli.factory_call`'s `tasks.get`
- The owner's plans a preview is fed with are a small store in the test's folder, the real factory a script that records
  its calls
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.request
from uuid import uuid4

from fastapi.testclient import TestClient
import psycopg
from psycopg.conninfo import conninfo_to_dict
import pytest
import yaml

from backend.identity import get_request_identity
from backend.routes.factory_preview import router
from lib.factory_client import factory_cli
from lib.factory_client.factory_task_code import FactoryTaskRef
from lib.foundation.addresses import address, tailnet_port
from lib.previews import factory_preview, preview_plans, preview_runtime
from lib.previews.factory_preview import get_preview, start_preview
from lib.previews.preview_runtime import Preview, PreviewError, PreviewNotConfigured, stop_preview
from tests.support.database import database_url_fixture  # noqa: F401
from tests.support.git import git
from tests.support.processes import file_server, free_ports, is_running, requires_proc, still_running
from tests.support.routes import request_identity, route_client

pytestmark = requires_proc

SERVER = file_server("{port.web}")
WEB = {"name": "web", "argv": SERVER, "ready_url": "http://127.0.0.1:{port.web}/"}
SERVED = {"processes": [WEB], "url": "http://127.0.0.1:{port.web}/app?x=1"}


@pytest.fixture(autouse=True)
def previews(tmp_path, monkeypatch) -> Path:
    """The scratch state root. Previews take ports from four free ones, and none outlives the test."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(preview_runtime, "PREVIEW_PORTS", free_ports(4))
    root = tmp_path / "state" / "gigachad-bot" / "factory-previews"
    yield root
    for directory in root.iterdir() if root.exists() else []:
        if directory.is_dir():
            stop_preview(directory.name)


def _task(
    tmp_path: Path, preview: dict[str, Any] | None, task_id: str = "task0001", review_preview: dict[str, Any] | None = None,
) -> FactoryTaskRef:
    """A task whose branch has a committed `factory.yaml` with *preview*; no worktree holds the branch, the checkout is on `main`."""
    checkout = (tmp_path / f"repo-{task_id}").resolve()
    git(tmp_path, "init", "-q", "-b", "main", str(checkout))
    git(checkout, "commit", "-q", "--allow-empty", "-m", "base")
    git(checkout, "switch", "-q", "-c", "task")
    document = {"preview": preview} if preview else {"gates": []}
    if review_preview:
        document["review_preview"] = review_preview
    (checkout / "factory.yaml").write_text(yaml.safe_dump(document))
    git(checkout, "add", "factory.yaml")
    git(checkout, "commit", "-q", "-m", "task")
    git(checkout, "switch", "-q", "main")
    return FactoryTaskRef(id=task_id, repo=str(checkout), branch="task", target="main", merged=None)


def _shell(line: str, **section: Any) -> dict[str, Any]:
    """A preview whose one process is the shell *line*. Nothing answers its `ready_url`."""
    process = {"name": "web", "argv": ["sh", "-c", line], "ready_url": "http://127.0.0.1:{port.web}/"}
    return {"processes": [process], "url": "http://127.0.0.1:{port.web}/", **section}


def _wait_for(task_id: str, state: str, seconds: float = 15.0) -> Preview:
    deadline = time.monotonic() + seconds
    while (preview := get_preview(task_id)) is None or preview.state != state:
        assert time.monotonic() < deadline, f"the preview did not become {state}: {preview}"
        time.sleep(0.05)
    return preview


def _state(task_id: str) -> preview_runtime.PreviewState:
    state = preview_runtime.read_state(task_id)
    assert state is not None
    return state


def _log(task_id: str) -> str:
    """The output of the preview's process, waited for until it has a line."""
    log = Path(_state(task_id).processes[0].log)
    deadline = time.monotonic() + 5
    while not log.read_text().endswith("\n") and time.monotonic() < deadline:
        time.sleep(0.05)
    return log.read_text()


def test_a_preview_starts_in_the_workspace_becomes_ready_behind_the_gate_and_stops_clean(tmp_path, previews):
    task = _task(tmp_path, SERVED)

    started = start_preview(task)

    state = _state(task.id)
    port, pid = state.ports["web"], state.processes[0].pid
    gate_url = f"{preview_runtime.preview_gate_url()}/app?x=1"
    assert started == Preview(state="starting", url=gate_url, error=None)
    assert port in preview_runtime.PREVIEW_PORTS
    assert os.getsid(pid) == pid and os.getpgid(pid) == pid
    assert _wait_for(task.id, "ready") == Preview(state="ready", url=gate_url, error=None)
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/factory.yaml", timeout=5) as response:
        assert yaml.safe_load(response.read())["preview"]["url"] == SERVED["url"]

    assert start_preview(task).state == "ready"
    assert _state(task.id).processes[0].pid == pid

    stop_preview(task.id)

    assert get_preview(task.id) is None
    assert still_running([pid], 5) == []
    assert preview_runtime._is_bindable(port)
    assert not (previews / task.id).exists()


@pytest.fixture
def machine_file(tmp_path, monkeypatch) -> Iterator[Path]:
    """This machine's own file, not yet written, with nothing read from an earlier one and no gate URL configured."""
    path = tmp_path / "machine.yaml"
    monkeypatch.setenv("GIGACHAD_MACHINE_FILE", str(path))
    monkeypatch.delenv("GIGACHAD_PREVIEW_URL", raising=False)
    preview_runtime._machine_gate_url.clear()
    yield path
    preview_runtime._machine_gate_url.clear()


REFUSED_MACHINE_FILE = "cores: many\n"


def test_a_configured_gate_url_wins_without_reading_the_machine_file(machine_file, monkeypatch):
    machine_file.write_text(REFUSED_MACHINE_FILE)
    monkeypatch.setenv("GIGACHAD_PREVIEW_URL", "https://previews.example/")

    assert preview_runtime.preview_gate_url() == "https://previews.example"


def test_the_gate_url_is_the_machines_tailnet_address(machine_file):
    machine_file.write_text("name: workstation\ntailnet: example-1234.ts.net\n")

    assert preview_runtime.preview_gate_url() == f"https://workstation.example-1234.ts.net:{tailnet_port('previewGate')}"


def test_the_gate_url_is_loopback_without_a_tailnet(machine_file):
    assert preview_runtime.preview_gate_url() == address("shared", "previewGate").url


def test_polls_share_one_reading_of_the_machine_file(machine_file):
    first = preview_runtime.preview_gate_url()
    machine_file.write_text(REFUSED_MACHINE_FILE)

    assert preview_runtime.preview_gate_url() == first


def test_a_refused_machine_file_fails_a_start_before_anything_runs(tmp_path, previews, machine_file):
    machine_file.write_text(REFUSED_MACHINE_FILE)
    task = _task(tmp_path, SERVED)

    with pytest.raises(PreviewError, match="cores"):
        start_preview(task)

    assert not (previews / task.id).exists()


@pytest.mark.parametrize("agent_folder", ["/elsewhere/agent", "/elsewhere/agent/harness-bridge/launch/a25ef7ff/agent"])
def test_the_processes_resolve_the_hosts_folders(tmp_path, monkeypatch, agent_folder: str):
    """Also when an agent session starts the preview, whose own agent folder is private to it."""
    monkeypatch.setenv("PI_CODING_AGENT_DIR", agent_folder)
    task = _task(tmp_path, _shell('echo "$PI_CODING_AGENT_DIR $XDG_STATE_HOME"; exec sleep 30'))

    start_preview(task)

    assert _log(task.id) == f"/elsewhere/agent {os.environ['XDG_STATE_HOME']}\n"


def test_the_processes_name_the_configs_environment_as_their_own_to_the_factory(tmp_path):
    task = _task(tmp_path, _shell('echo "$FACTORY_SANDBOX_ENV"; exec sleep 30', env={"DATA": "{data_dir}", "STORE": "x"}))

    start_preview(task)

    assert _log(task.id) == "DATA,STORE\n"


def test_the_processes_are_told_the_main_checkout(tmp_path):
    """Their own code is an export without `.git`, so git cannot tell them."""
    task = _task(tmp_path, _shell('echo "$GIGACHAD_MAIN_CHECKOUT"; exec sleep 30'))

    start_preview(task)

    assert _log(task.id) == f"{task.repo}\n"


def test_the_processes_get_the_configs_environment_and_none_of_the_backends(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", "postgresql://real/app")
    line = 'echo "url=[$GIGACHAD_DATABASE_URL] data=$DATA home=$HOME repo={repo_path}"; exec sleep 30'
    task = _task(tmp_path, _shell(line, env={"DATA": "{data_dir}"}))

    start_preview(task)

    data_dir = Path(_state(task.id).data_dir)
    assert _log(task.id) == f"url=[] data={data_dir} home={os.environ['HOME']} repo={task.repo}\n"
    assert data_dir.is_dir()
    assert get_preview(task.id).state == "starting"


def test_a_process_that_exits_at_once_reads_failed_with_its_log_tail_and_starts_again(tmp_path):
    task = _task(tmp_path, _shell("echo no such module >&2; exit 3"))

    start_preview(task)

    failed = _wait_for(task.id, "failed")
    assert failed.url is None
    assert failed.error == "The preview process web is not running:\nno such module"
    first = _state(task.id).processes[0]

    assert start_preview(task).state == "starting"
    assert (_state(task.id).processes[0].pid, _state(task.id).processes[0].start_ticks) != (first.pid, first.start_ticks)


def test_a_preview_that_never_answers_fails_after_its_timeout(tmp_path):
    task = _task(tmp_path, _shell("echo compiling; exec sleep 30", ready_timeout_s=60))

    assert start_preview(task).state == "starting"
    assert _log(task.id) == "compiling\n"
    assert get_preview(task.id).state == "starting"
    state = _state(task.id)
    state.started_at -= 60
    preview_runtime.write_state(state)

    failed = get_preview(task.id)
    assert (failed.state, failed.error) == ("failed", "The preview was not ready after 60 s: web:\ncompiling")
    pid = _state(task.id).processes[0].pid
    assert is_running(pid)

    stop_preview(task.id)

    assert still_running([pid], 5) == []


def test_a_preview_whose_processes_were_killed_reads_failed(tmp_path):
    task = _task(tmp_path, SERVED)
    start_preview(task)
    _wait_for(task.id, "ready")

    os.killpg(_state(task.id).processes[0].pid, signal.SIGKILL)

    assert _wait_for(task.id, "failed").error.startswith("The preview process web is not running")
    stop_preview(task.id)
    assert get_preview(task.id) is None


@pytest.mark.parametrize("stale", [{"boot_id": "another-boot"}, {"start_ticks": 1}])
def test_state_from_another_boot_or_a_reused_pid_reads_failed_and_stop_leaves_the_process_alone(tmp_path, previews, stale):
    task = _task(tmp_path, SERVED)
    start_preview(task)
    _wait_for(task.id, "ready")
    state = _state(task.id)
    pid = state.processes[0].pid
    try:
        state.boot_id = stale.get("boot_id", state.boot_id)
        state.processes[0].start_ticks = stale.get("start_ticks", state.processes[0].start_ticks)
        preview_runtime.write_state(state)

        assert get_preview(task.id).state == "failed"

        stop_preview(task.id)

        assert get_preview(task.id) is None
        assert not (previews / task.id).exists()
        assert is_running(pid)
    finally:
        os.killpg(pid, signal.SIGKILL)
        preview_runtime.reap_children()
    assert still_running([pid], 5) == []


def test_a_start_fails_when_the_ports_run_out_and_leaves_nothing(tmp_path, previews, monkeypatch):
    (first,) = free_ports(1)
    monkeypatch.setattr(preview_runtime, "PREVIEW_PORTS", range(first, first + 1))
    holder, late = _task(tmp_path, SERVED, "holder01"), _task(tmp_path, SERVED, "late0001")
    start_preview(holder)
    assert _state(holder.id).ports == {"web": first}

    with pytest.raises(PreviewError, match=f"No free preview port for web in {first}-{first}"):
        start_preview(late)

    assert get_preview(late.id) is None
    assert not (previews / late.id).exists()

    stop_preview(holder.id)
    assert start_preview(late).state == "starting"
    assert _state(late.id).ports == {"web": first}


def test_an_unreadable_state_of_another_task_does_not_block_a_start(tmp_path, previews):
    (previews / "broken01").mkdir(parents=True)
    (previews / "broken01" / "state.json").write_text('{"written by": "an older build"}')

    assert start_preview(_task(tmp_path, SERVED)).state == "starting"
    # `stop_preview` still refuses a state it cannot read: the fixture's teardown must not meet it.
    shutil.rmtree(previews / "broken01")


def test_a_port_something_else_listens_on_is_skipped(tmp_path):
    first = preview_runtime.PREVIEW_PORTS.start
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", first))
        listener.listen()

        start_preview(_task(tmp_path, SERVED))

    assert _state("task0001").ports["web"] > first


def test_a_start_that_cannot_run_leaves_nothing(tmp_path, previews):
    with pytest.raises(PreviewNotConfigured, match="has no preview section"):
        start_preview(_task(tmp_path, None, "plain001"))
    with pytest.raises(PreviewError, match=r"\{database_url\}"):
        start_preview(_task(tmp_path, _shell("true", env={"URL": "{database_url}"}), "nodb0001"))
    with pytest.raises(PreviewError, match="is invalid"):
        start_preview(_task(tmp_path, {"processes": [], "url": "http://127.0.0.1:1/"}, "empty001"))
    missing = _task(tmp_path, {**SERVED, "processes": [{**WEB, "argv": ["no-such-command-here"]}]}, "nocmd001")
    with pytest.raises(PreviewError, match=r"The preview did not start: .*no-such-command-here"):
        start_preview(missing)

    assert [entry.name for entry in previews.iterdir()] == ["lock"]


@dataclass(frozen=True)
class SlowSetup:
    """A preview section whose setup stays in its slow part until `release`."""

    runs: Path
    released: Path

    def section(self) -> dict[str, Any]:
        line = f"echo run >> {self.runs}; while [ ! -e {self.released} ]; do sleep 0.05; done"
        return {**SERVED, "setup": [["sh", "-c", line]]}

    def wait_until_entered(self, count: int = 1) -> None:
        deadline = time.monotonic() + 10
        while not self.runs.exists() or len(self.runs.read_text().splitlines()) < count:
            assert time.monotonic() < deadline, "the setup did not begin"
            time.sleep(0.05)

    def release(self) -> None:
        self.released.touch()


@pytest.fixture
def slow_setup(tmp_path) -> Iterator[SlowSetup]:
    setup = SlowSetup(runs=tmp_path / "setup-runs", released=tmp_path / "setup-released")
    yield setup
    setup.release()


@pytest.fixture
def threads(slow_setup) -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(max_workers=3) as executor:
        yield executor
        slow_setup.release()


def test_a_preview_in_its_slow_setup_holds_back_no_other_preview(tmp_path, slow_setup, threads):
    slow = _task(tmp_path, slow_setup.section(), "slow0001")
    other = _task(tmp_path, SERVED, "other001")
    slow_start = threads.submit(start_preview, slow)
    slow_setup.wait_until_entered()

    assert threads.submit(start_preview, other).result(timeout=10).state == "starting"
    assert threads.submit(start_preview, other).result(timeout=10).state in ("starting", "ready")
    assert get_preview(slow.id).state == "starting"
    assert not slow_start.done()
    assert _state(slow.id).ports["web"] != _state(other.id).ports["web"]


def test_previews_in_their_setup_at_once_get_different_ports(tmp_path, slow_setup, threads):
    tasks = [_task(tmp_path, slow_setup.section(), f"both000{number}") for number in range(3)]

    starts = [threads.submit(start_preview, task) for task in tasks]
    slow_setup.wait_until_entered(count=3)

    assert len({_state(task.id).ports["web"] for task in tasks}) == 3
    slow_setup.release()
    assert [start.result(timeout=10).state for start in starts] == ["starting"] * 3


def test_two_starts_of_a_preview_run_one_after_the_other(tmp_path, slow_setup, threads):
    task = _task(tmp_path, slow_setup.section())
    first = threads.submit(start_preview, task)
    slow_setup.wait_until_entered()

    second = threads.submit(start_preview, task)

    with pytest.raises(TimeoutError):
        second.result(timeout=0.5)
    slow_setup.release()
    assert first.result(timeout=10).state == "starting"
    assert second.result(timeout=10).state in ("starting", "ready")
    assert slow_setup.runs.read_text() == "run\n"


def test_a_preview_stopped_during_its_setup_stays_stopped(tmp_path, previews, slow_setup, threads):
    task = _task(tmp_path, slow_setup.section())
    start = threads.submit(start_preview, task)
    slow_setup.wait_until_entered()

    stop = threads.submit(stop_preview, task.id)
    slow_setup.release()
    start.result(timeout=10)
    stop.result(timeout=20)

    assert get_preview(task.id) is None
    assert not (previews / task.id).exists()


def test_a_preview_with_a_database_gets_an_empty_one_named_after_the_task_and_stop_drops_it(tmp_path, monkeypatch, database_url):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", database_url)
    # Preview databases are server-wide: a suite running beside this one must not get the same name.
    task_id = f"withdb{uuid4().hex[:8]}"
    name = f"gigachad_preview_{task_id}"
    task = _task(tmp_path, _shell('echo "$DATABASE"; exec sleep 30', database=True, env={"DATABASE": "{database_url}"}), task_id)

    def exists() -> bool:
        with psycopg.connect(database_url) as connection:
            return connection.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone() is not None

    start_preview(task)

    assert _state(task.id).database == name
    with psycopg.connect(_log(task.id).strip()) as connection:
        assert connection.execute("SELECT current_database()").fetchone() == (name,)
        assert connection.execute("SELECT count(*) FROM pg_tables WHERE schemaname = 'public'").fetchone() == (0,)

    stop_preview(task.id)

    assert not exists()


TASK_ID = "6f1c2a3b-4d5e-4f60-8a7b-9c0d1e2f3a4b"
PLAIN_ID = "0d1e2f3a-4d5e-4f60-8a7b-9c0d1e2f3a4b"


@pytest.fixture
def tasks(tmp_path, monkeypatch) -> dict[str, FactoryTaskRef]:
    """The core's tasks behind a fake `factory_call`'s `tasks.get` (by id prefix, like the core)."""
    known: dict[str, FactoryTaskRef] = {}

    async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> dict[str, Any]:
        assert action == "tasks.get"
        task = next((task for task_id, task in known.items() if task_id.startswith(params["id"])), None)
        if task is None:
            raise factory_cli.FactoryCallError("not_found", "no task has that id")
        return {
            "id": task.id, "repo": task.repo, "branch": "task", "state": "running", "running": False,
            "merged": None, "settings": {"branch": "main", "maxRounds": 3},
        }

    monkeypatch.setattr(factory_cli, "factory_call", factory_call)
    return known


def _client(has_host_access: bool = True) -> TestClient:
    return route_client(router, overrides={get_request_identity: request_identity(has_host_access)})


def test_the_routes_start_show_and_stop_a_tasks_preview(tmp_path, tasks):
    task = tasks[TASK_ID] = _task(tmp_path, SERVED, TASK_ID)
    client = _client()
    path = "/api/factory/tasks/6f1c2a3b/preview"
    gate_url = f"{preview_runtime.preview_gate_url()}/app?x=1"

    absent = client.get(path)
    assert (absent.status_code, absent.json()) == (200, None)

    started = client.post(f"{path}/start")
    assert (started.status_code, started.json()) == (200, {"state": "starting", "url": gate_url, "error": None})
    _wait_for(task.id, "ready")
    assert client.get(path).json() == {"state": "ready", "url": gate_url, "error": None}

    stopped = client.post(f"{path}/stop")
    assert (stopped.status_code, stopped.json()) == (200, {"state": "stopped", "url": None, "error": None})
    assert client.get(path).json() is None
    assert client.post(f"{path}/stop").json()["state"] == "stopped"


def test_reading_and_stopping_a_preview_by_full_id_ask_the_core_nothing(tmp_path, monkeypatch):
    async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> dict[str, Any]:
        raise AssertionError(f"{action} was called")

    monkeypatch.setattr(factory_cli, "factory_call", factory_call)
    start_preview(_task(tmp_path, SERVED, TASK_ID))
    client = _client()
    path = f"/api/factory/tasks/{TASK_ID}/preview"

    assert client.get(path).json()["state"] in ("starting", "ready")
    assert client.post(f"{path}/stop").json()["state"] == "stopped"
    assert client.get(path).json() is None


def test_the_routes_refuse_unknown_tasks_missing_previews_and_logins_without_host_access(tmp_path, tasks):
    plain = tasks[PLAIN_ID] = _task(tmp_path, None, PLAIN_ID)
    client = _client()

    unknown = client.get("/api/factory/tasks/abcdef01/preview")
    assert (unknown.status_code, unknown.json()["detail"]["code"]) == (404, "not_found")
    assert client.post("/api/factory/tasks/abcdef01/preview/start").status_code == 404
    assert client.post("/api/factory/tasks/abcdef01/preview/stop").status_code == 404
    assert client.get("/api/factory/tasks/not-an-id!/preview").status_code == 422
    unconfigured = client.post(f"/api/factory/tasks/{plain.id}/preview/start")
    assert unconfigured.status_code == 409
    assert "has no preview section" in unconfigured.json()["detail"]

    outsider = _client(has_host_access=False)
    assert outsider.get(f"/api/factory/tasks/{plain.id}/preview").status_code == 403
    assert outsider.post(f"/api/factory/tasks/{plain.id}/preview/start").status_code == 403
    assert outsider.post(f"/api/factory/tasks/{plain.id}/preview/stop").status_code == 403


def test_a_preview_runs_in_an_export_of_the_task_branch_and_never_touches_the_worktree(tmp_path, previews):
    line = f"echo marked > marker && exec {shlex.join(SERVER)}"
    task = _task(tmp_path, _shell(line))
    worktrees_before = git(task.repo, "worktree", "list")

    start_preview(task)
    _wait_for(task.id, "ready")

    checkout = previews / task.id / "checkout"
    assert (checkout / "marker").read_text() == "marked\n"
    assert (checkout / "factory.yaml").is_file()
    assert git(task.repo, "status", "--porcelain") == ""

    stop_preview(task.id)

    assert not (previews / task.id).exists()
    assert git(task.repo, "worktree", "list") == worktrees_before


def test_a_failing_setup_command_raises_with_its_output_and_leaves_nothing(tmp_path, previews):
    task = _task(tmp_path, {**SERVED, "setup": [["sh", "-c", "echo setup went wrong; exit 1"]]})

    with pytest.raises(PreviewError) as raised:
        start_preview(task)

    assert str(raised.value).endswith("setup went wrong")
    assert not (previews / task.id).exists()


BACKENDS_SERVER = "postgresql://prod@production:5433/app"


@pytest.mark.parametrize(
    ("backends_server", "preview_server", "password"),
    [
        pytest.param("postgresql://dev@db:5432/app", None, {"password": "of-the-backend"}, id="backend's server"),
        pytest.param("postgresql://dev:own@db:5432/app", None, {"password": "own"}, id="backend's server with a password"),
        pytest.param(BACKENDS_SERVER, "postgresql://dev@db:5432/app", {}, id="preview server"),
        pytest.param(BACKENDS_SERVER, "postgresql://dev:own@db:5432/app", {"password": "own"}, id="preview server with a password"),
    ],
)
def test_a_preview_database_url_carries_the_backends_password_only_on_the_backends_server(
    monkeypatch, backends_server, preview_server, password
):
    monkeypatch.setenv("PGPASSWORD", "of-the-backend")
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", backends_server)
    if preview_server:
        monkeypatch.setenv("GIGACHAD_PREVIEW_DATABASE_URL", preview_server)

    connection = conninfo_to_dict(preview_runtime._preview_database_url("gigachad_preview_x"))

    assert connection == {"user": "dev", "host": "db", "port": "5432", "dbname": "gigachad_preview_x", **password}


def test_a_previews_database_is_made_and_dropped_on_the_preview_server(tmp_path, monkeypatch, database_url):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", "postgresql://prod@127.0.0.1:1/unreachable")
    monkeypatch.setenv("GIGACHAD_PREVIEW_DATABASE_URL", database_url)
    task = _task(tmp_path, _shell("exec sleep 30", database=True), f"server{uuid4().hex[:8]}")

    def exists() -> bool:
        with psycopg.connect(database_url) as connection:
            query = "SELECT 1 FROM pg_database WHERE datname = %s"
            return connection.execute(query, (f"gigachad_preview_{task.id}",)).fetchone() is not None

    start_preview(task)
    assert exists()

    stop_preview(task.id)
    assert not exists()


REVIEW_TASK_ID = "4b5c6d7e-8f90-4a1b-9c2d-3e4f5a6b7c8d"
GATE = {"name": "gate", "argv": file_server("{port.gate}"), "ready_url": "http://127.0.0.1:{port.gate}/"}


def _reviewed_task(
    tmp_path: Path, preview: dict[str, Any], review_preview: dict[str, Any] | None = None, task_id: str = REVIEW_TASK_ID,
) -> FactoryTaskRef:
    """A task whose *preview* has a review gate, its branch checked out as the factory runs a review preview."""
    task = _task(tmp_path, {**preview, "review_gate": GATE}, task_id, review_preview)
    git(task.repo, "switch", "-q", "task")
    return task


def _review(command: str, task: FactoryTaskRef, monkeypatch, capsys) -> tuple[int, str, str]:
    """Exit code, stdout and stderr of `python -m lib.previews.factory_preview <command>`, run like factory/preview.sh does.

    Polls faster than the script.
    """
    monkeypatch.setattr(factory_preview, "REVIEW_POLL_SECONDS", 0.05)
    monkeypatch.chdir(task.repo)
    monkeypatch.setenv("FACTORY_TASK_ID", task.id)
    exit_code = factory_preview._main([command])
    output = capsys.readouterr()
    return exit_code, output.out, output.err


def test_a_review_start_blocks_until_every_process_answers_and_prints_the_url_on_its_own_gate_last(tmp_path, monkeypatch, capsys):
    slow_web = {**WEB, "argv": ["sh", "-c", f"sleep 0.3; exec {shlex.join(SERVER)}"]}
    task = _reviewed_task(tmp_path, {**SERVED, "processes": [slow_web]})

    exit_code, stdout, _ = _review("review-start", task, monkeypatch, capsys)

    state = _state(f"review-{task.id}")
    assert exit_code == 0
    assert stdout.splitlines()[-1] == f"http://127.0.0.1:{state.ports['gate']}/app?x=1"
    assert [process.name for process in state.processes] == ["web", "gate"]
    assert all(preview_runtime.responds(process.ready_url) for process in state.processes)


@pytest.mark.parametrize(
    ("line", "review_preview", "error"),
    [
        ("echo broken >&2; exit 3", None, "The preview process web is not running:\nbroken"),
        # The factory's 16 s leave the start 1 s before it keeps `REVIEW_TEARDOWN_SECONDS` for its teardown.
        ("echo compiling; exec sleep 30", {"ready_timeout_s": 16}, "The preview was not ready after 1 s: web"),
    ],
)
def test_a_failed_or_timed_out_review_start_leaves_nothing(tmp_path, previews, monkeypatch, capsys, line, review_preview, error):
    pid_file = tmp_path / "pids"
    task = _reviewed_task(tmp_path, _shell(f"echo $$ >> {pid_file}; {line}"), review_preview)

    exit_code, stdout, stderr = _review("review-start", task, monkeypatch, capsys)

    assert (exit_code, stdout) == (1, "")
    assert stderr.startswith(error)
    assert [entry.name for entry in previews.iterdir()] == ["lock"]
    assert still_running([int(pid) for pid in pid_file.read_text().split()], 5) == []


def test_a_failed_review_start_drops_its_database(tmp_path, monkeypatch, capsys, database_url):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", database_url)
    # Preview databases are server-wide: a suite running beside this one must not get the same name.
    task = _reviewed_task(tmp_path, _shell("exit 3", database=True), task_id=str(uuid4()))

    assert _review("review-start", task, monkeypatch, capsys)[0] == 1

    with psycopg.connect(database_url) as connection:
        query = "SELECT 1 FROM pg_database WHERE datname = %s"
        assert connection.execute(query, (f"gigachad_preview_review-{task.id}",)).fetchone() is None


def test_a_review_stop_frees_what_its_start_took_spares_the_ui_preview_and_may_run_again(tmp_path, previews, monkeypatch, capsys):
    task = _reviewed_task(tmp_path, SERVED)
    start_preview(task)
    assert _review("review-start", task, monkeypatch, capsys)[0] == 0
    review = _state(f"review-{task.id}")

    assert _review("review-stop", task, monkeypatch, capsys) == (0, "", "")
    assert _review("review-stop", task, monkeypatch, capsys) == (0, "", "")

    assert not (previews / f"review-{task.id}").exists()
    assert still_running([process.pid for process in review.processes], 5) == []
    assert all(preview_runtime._is_bindable(port) for port in review.ports.values())
    assert _wait_for(task.id, "ready").state == "ready"


PLAN_STORE = "app/faster-start"
WAVE_LOG = Path(PLAN_STORE, "run", "waves", "faster-start", "1", "0a1b2c3d", "wave.jsonl")
WAVE_ID = "0a1b2c3d-0000-4000-8000-000000000000"
REAL_FACTORY = """
import json, os, sys
with open(os.environ["FACTORY_CALLS"], "a") as calls:
    print(json.dumps({"argv": sys.argv[1:], "home": os.environ["PI_CODING_AGENT_DIR"], "path": os.environ["PATH"]}), file=calls)
catalogue = {"waves.get": {"mutates": False}, "waves.cancel": {"mutates": True}, "brainstorm.call": {"mutates": True}}
print(json.dumps(catalogue if sys.argv[1] == "actions" else {"answered": sys.argv[1]}))
"""


def _write_log(file: Path, *data: dict[str, Any]) -> None:
    """A factory log whose every line adds or records one of *data*."""
    file.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"seq": seq, "op": "add", "id": f"{file.stem}-{seq}", "data": entry} for seq, entry in enumerate(data, start=1)]
    file.write_text("".join(f"{json.dumps(line)}\n" for line in lines))


def _log_data(file: Path) -> list[dict[str, Any]]:
    return [json.loads(line)["data"] for line in file.read_text().splitlines()]


def _files(folder: Path) -> dict[Path, bytes]:
    return {file: file.read_bytes() for file in folder.rglob("*") if file.is_file()}


@pytest.fixture
def owner(tmp_path, monkeypatch) -> preview_plans.PlanSource:
    """An owner with one started plan over an existing repository and one that is gone; its factory records its calls."""
    repository, gone, stores = tmp_path / "git" / "app", tmp_path / "git" / "gone", tmp_path / "owner" / "stores"
    repository.mkdir(parents=True)
    plan = {"plan_name": "faster-start", "factory_plans": [PLAN_STORE], "sessions": ["owners-session"]}
    _write_log(stores / "app/brainstorm/run/plan.jsonl", plan)
    specifications = [{"title": "own", "repo": ""}, {"title": "named", "repo": str(repository)}, {"title": "gone", "repo": str(gone)}]
    _write_log(stores / "app/brainstorm/run/specification.jsonl", *specifications)
    declared = {"kind": "declared", "repo": str(repository), "brainstormRepo": str(repository), "worktree": str(tmp_path / "worktree")}
    _write_log(stores / PLAN_STORE / "run/plan.jsonl", declared, {"kind": "landed"})
    _write_log(stores / WAVE_LOG, {"repo": str(repository), "title": "wave"}, {"kind": "start"})
    _write_log(stores / WAVE_LOG.parent / "sessions/session.jsonl", {"large": True})
    agent_dir = tmp_path / "owner" / "agent"
    (agent_dir / "factory" / "waves").mkdir(parents=True)
    (agent_dir / "factory" / "brainstorm-sessions").mkdir()
    (agent_dir / "factory" / "waves" / WAVE_ID).symlink_to(stores / WAVE_LOG.parent)
    real_factory = tmp_path / "owner" / "factory.py"
    real_factory.write_text(REAL_FACTORY)
    monkeypatch.setenv("FACTORY_CALLS", str(tmp_path / "calls.jsonl"))
    return preview_plans.PlanSource(repository, stores, agent_dir, [sys.executable, str(real_factory)])


@pytest.fixture
def fed(tmp_path, owner) -> preview_plans.FedFolders:
    data_dir = tmp_path / "data"
    folders = preview_plans.FedFolders(data_dir, data_dir / "memory_store")
    preview_plans.write_fed_data(owner, folders)
    return folders


def _call_stand_in(fed: preview_plans.FedFolders, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([fed.stand_in, *arguments], capture_output=True, text=True, check=False)


def _real_calls() -> list[dict[str, Any]]:
    """The calls that reached the real factory, but for the readings of its catalogue."""
    calls = [json.loads(line) for line in Path(os.environ["FACTORY_CALLS"]).read_text().splitlines()]
    return [call for call in calls if call["argv"] != ["actions", "--json"]]


def test_feeding_copies_plans_and_waves_with_the_paths_rewritten_and_leaves_the_source_untouched(tmp_path, owner):
    before = _files(tmp_path / "owner")
    data_dir = tmp_path / "data"
    folders = preview_plans.FedFolders(data_dir, data_dir / "memory_store")

    assert preview_plans.write_fed_data(owner, folders) == 1

    copy, gone_copy = str(folders.repositories / "app"), str(folders.repositories / "gone")
    brainstorm = folders.stores / "app/brainstorm/run"
    assert _log_data(brainstorm / "plan.jsonl") == [{"plan_name": "faster-start", "factory_plans": [PLAN_STORE]}]
    assert [data["repo"] for data in _log_data(brainstorm / "specification.jsonl")] == ["", copy, gone_copy]
    declared, landed = _log_data(folders.stores / PLAN_STORE / "run/plan.jsonl")
    assert (declared["repo"], declared["brainstormRepo"], landed) == (copy, copy, {"kind": "landed"})
    assert Path(declared["worktree"]).is_relative_to(data_dir)
    assert _log_data(folders.stores / WAVE_LOG) == [{"repo": copy, "title": "wave"}, {"kind": "start"}]
    assert not (folders.stores / WAVE_LOG.parent / "sessions").exists()
    assert git(copy, "ls-files") == "" and git(copy, "rev-parse", "HEAD")
    assert not Path(gone_copy).exists()
    assert _files(tmp_path / "owner") == before


@pytest.mark.parametrize(
    ("action", "params"),
    [
        ("waves.cancel", {"id": "0a1b2c3d-0000-4000-8000-000000000000"}),
        ("waves.explode", {}),
        ("slot", {}),
        ("brainstorm.call", {"repo": "{real}", "record": "idea", "op": "add"}),
        ("brainstorm.call", {"repo": "{copy}", "record": "specification", "op": "add", "data": {"repo": "{real}"}}),
    ],
)
def test_a_fed_preview_refuses_what_could_change_the_real_factory_without_calling_it(owner, fed, action, params):
    places = {"{real}": str(owner.repository), "{copy}": str(fed.repositories / "app")}
    filled = json.dumps(params)
    for place, path in places.items():
        filled = filled.replace(place, path)

    on_stderr = _call_stand_in(fed, action, filled, "--json")
    on_stdout = _call_stand_in(fed, action, filled, "--call")

    assert (on_stderr.returncode, on_stdout.returncode) == (1, 1)
    assert on_stderr.stderr.startswith("factory: refused: ")
    assert json.loads(on_stdout.stdout)["error"]["code"] == "refused"
    assert _real_calls() == []


def test_a_fed_preview_reads_the_real_factory_and_changes_its_copy_without_reach_of_it(fed):
    read = _call_stand_in(fed, "waves.get", "{}", "--json")
    change = _call_stand_in(fed, "brainstorm.call", json.dumps({"repo": str(fed.repositories / "app")}), "--json")

    assert [json.loads(run.stdout) for run in (read, change)] == [{"answered": "waves.get"}, {"answered": "brainstorm.call"}]
    read_call, change_call = _real_calls()
    assert (Path(read_call["home"]) / "factory" / "waves").exists()
    assert os.listdir(Path(change_call["home"]) / "factory") == ["brainstorm-sessions"]
    assert os.listdir(change_call["path"]) == ["git"]


def test_the_fed_factory_home_links_each_copied_wave_to_its_home_in_the_previews_store(tmp_path, owner):
    before = _files(tmp_path / "owner")
    data_dir = tmp_path / "data"
    folders = preview_plans.FedFolders(data_dir, data_dir / "memory_store")

    preview_plans.write_fed_data(owner, folders)
    _call_stand_in(folders, "waves.get", "{}", "--json")

    (read_call,) = _real_calls()
    fed_link = Path(read_call["home"], "factory", "waves", WAVE_ID)
    assert fed_link.resolve() == (folders.stores / WAVE_LOG.parent).resolve()
    assert (owner.agent_dir / "factory" / "waves" / WAVE_ID).resolve() == (owner.stores / WAVE_LOG.parent).resolve()
    assert _files(tmp_path / "owner") == before


@pytest.mark.skipif(shutil.which("bun") is None, reason="needs bun")
def test_feeding_an_app_with_the_sample_plan_leaves_only_the_owners_plans(tmp_path, owner, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "factory"))
    from preview_sample_plan import add_sample_plan

    folders = preview_plans.FedFolders(tmp_path / "data", tmp_path / "data" / "memory_store")
    sample_repository = folders.data_dir / "sample-repository"
    git(tmp_path, "init", "-q", "-b", "main", str(sample_repository))
    git(sample_repository, "commit", "-q", "--allow-empty", "-m", "base")
    add_sample_plan(sample_repository, folders.data_dir, folders.stores)
    assert (folders.stores / "sample-repository" / "brainstorm").exists()

    preview_plans.write_fed_data(owner, folders)

    assert [log.relative_to(folders.stores) for log in folders.stores.rglob("wave.jsonl")] == [WAVE_LOG]
    assert not any(folders.stores.glob("sample-repository/*"))
    assert [entry.name for entry in (folders.read_agent_dir / "factory" / "waves").iterdir()] == [WAVE_ID]
    assert "owner's real plans" in _call_stand_in(folders, "waves.cancel", "{}").stderr


def test_a_preview_whose_backend_does_not_use_the_stand_in_keeps_nothing_it_was_fed(tmp_path, owner, monkeypatch):
    commands = tmp_path / "commands"
    commands.mkdir()
    for name in ("factory", "bun"):
        (commands / name).write_text(f"#!/bin/sh\necho {sys.executable}\n")
        (commands / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{commands}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(owner.agent_dir))
    monkeypatch.setenv("MEMORY_STORE_ROOT", str(owner.stores))
    # The stand-in `bun` cannot read this machine's settings, which hold the gate's address.
    monkeypatch.setenv("GIGACHAD_PREVIEW_URL", "https://previews.example")
    # Two plain file servers: the backend answers the check with an error of its own.
    processes = [
        {"name": name, "argv": [sys.executable, "-m", "http.server", f"{{port.{name}}}", "--bind", "127.0.0.1"],
         "ready_url": f"http://127.0.0.1:{{port.{name}}}/"}
        for name in preview_plans.FACTORY_CALLERS
    ]
    url = "http://127.0.0.1:{port.backend}/preview/{port.backend}"
    task = _task(tmp_path, {"processes": processes, "url": url, "env": {"MEMORY_STORE_ROOT": "{data_dir}/memory_store"}})
    start_preview(task)
    _wait_for(task.id, "ready")
    state = _state(task.id)

    with pytest.raises(PreviewError, match="does not use the stand-in"):
        preview_plans.feed_preview(state.url, owner.repository)

    assert _files(Path(state.data_dir)) == {}
