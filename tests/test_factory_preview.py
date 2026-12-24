"""A factory task's preview starts from its workspace's `factory.yaml`, reads `ready` or `failed`, and stops clean.

- The task's code is a branch of a throwaway git repository whose checkout stays on `main`, the
  preview process `python -m http.server` or a shell line
- State goes to a scratch `XDG_STATE_HOME`, ports come from a few free ones instead of 8100-8199, and whatever a test
  leaves running is stopped after it
- The database tests need the test database (`POSTGRES_TEST_DATABASE_URL`), without one they skip; the routes find
  the task on a fake `lib.factory_cli.factory_call`'s `tasks.get`
"""

from collections.abc import Iterator
import os
from pathlib import Path
import shutil
import signal
import socket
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
from lib import factory_cli, factory_preview
from lib.addresses import address, tailnet_port
from lib.factory_preview import Preview, PreviewError, PreviewNotConfigured, get_preview, start_preview, stop_preview
from lib.factory_task_code import FactoryTaskRef
from tests.conftest import git, is_running, requires_proc, still_running
from tests.support.routes import request_identity, route_client

pytestmark = requires_proc

SERVER = [sys.executable, "-m", "http.server", "{port.web}", "--bind", "127.0.0.1"]
WEB = {"name": "web", "argv": SERVER, "ready_url": "http://127.0.0.1:{port.web}/"}
SERVED = {"processes": [WEB], "url": "http://127.0.0.1:{port.web}/app?x=1"}


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(autouse=True)
def previews(tmp_path, monkeypatch) -> Path:
    """The scratch state root. Previews take ports from four free ones, and none outlives the test."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    first = _free_port()
    monkeypatch.setattr(factory_preview, "PREVIEW_PORTS", range(first, first + 4))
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


def _state(task_id: str) -> factory_preview.PreviewState:
    state = factory_preview._read_state(task_id)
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
    gate_url = f"{factory_preview.preview_gate_url()}/app?x=1"
    assert started == Preview(state="starting", url=gate_url, error=None)
    assert port in factory_preview.PREVIEW_PORTS
    assert os.getsid(pid) == pid and os.getpgid(pid) == pid
    assert _wait_for(task.id, "ready") == Preview(state="ready", url=gate_url, error=None)
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/factory.yaml", timeout=5) as response:
        assert yaml.safe_load(response.read())["preview"]["url"] == SERVED["url"]

    assert start_preview(task).state == "ready"
    assert _state(task.id).processes[0].pid == pid

    stop_preview(task.id)

    assert get_preview(task.id) is None
    assert still_running([pid], 5) == []
    assert factory_preview._is_bindable(port)
    assert not (previews / task.id).exists()


@pytest.fixture
def machine_file(tmp_path, monkeypatch) -> Iterator[Path]:
    """This machine's own file, not yet written, with nothing read from an earlier one and no gate URL configured."""
    path = tmp_path / "machine.yaml"
    monkeypatch.setenv("GIGACHAD_MACHINE_FILE", str(path))
    monkeypatch.delenv("GIGACHAD_PREVIEW_URL", raising=False)
    factory_preview._machine_gate_url.clear()
    yield path
    factory_preview._machine_gate_url.clear()


REFUSED_MACHINE_FILE = "cores: many\n"


def test_a_configured_gate_url_wins_without_reading_the_machine_file(machine_file, monkeypatch):
    machine_file.write_text(REFUSED_MACHINE_FILE)
    monkeypatch.setenv("GIGACHAD_PREVIEW_URL", "https://previews.example/")

    assert factory_preview.preview_gate_url() == "https://previews.example"


def test_the_gate_url_is_the_machines_tailnet_address(machine_file):
    machine_file.write_text("name: workstation\ntailnet: example-1234.ts.net\n")

    assert factory_preview.preview_gate_url() == f"https://workstation.example-1234.ts.net:{tailnet_port('previewGate')}"


def test_the_gate_url_is_loopback_without_a_tailnet(machine_file):
    assert factory_preview.preview_gate_url() == address("shared", "previewGate").url


def test_polls_share_one_reading_of_the_machine_file(machine_file):
    first = factory_preview.preview_gate_url()
    machine_file.write_text(REFUSED_MACHINE_FILE)

    assert factory_preview.preview_gate_url() == first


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
    factory_preview._write_state(state)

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
        factory_preview._write_state(state)

        assert get_preview(task.id).state == "failed"

        stop_preview(task.id)

        assert get_preview(task.id) is None
        assert not (previews / task.id).exists()
        assert is_running(pid)
    finally:
        os.killpg(pid, signal.SIGKILL)
        factory_preview._reap()
    assert still_running([pid], 5) == []


def test_a_start_fails_when_the_ports_run_out_and_leaves_nothing(tmp_path, previews, monkeypatch):
    first = _free_port()
    monkeypatch.setattr(factory_preview, "PREVIEW_PORTS", range(first, first + 1))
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
    first = factory_preview.PREVIEW_PORTS.start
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


def test_stopping_a_task_without_a_preview_is_fine():
    stop_preview("nothing01")

    assert get_preview("nothing01") is None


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
    gate_url = f"{factory_preview.preview_gate_url()}/app?x=1"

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
    line = f"echo marked > marker && exec {' '.join(SERVER)}"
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


@pytest.mark.parametrize(
    ("server_url", "password"),
    [("postgresql://dev@db:5432/app", "from-environment"), ("postgresql://dev:own@db:5432/app", "own")],
)
def test_a_preview_database_url_carries_the_backends_password(monkeypatch, server_url, password):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", server_url)
    monkeypatch.setenv("PGPASSWORD", "from-environment")

    connection = conninfo_to_dict(factory_preview._preview_database_url("gigachad_preview_x"))

    assert connection == {"user": "dev", "password": password, "host": "db", "port": "5432", "dbname": "gigachad_preview_x"}


@pytest.mark.parametrize(
    ("server_url", "password"),
    [("postgresql://dev@development:5432/app", {}), ("postgresql://dev:own@development:5432/app", {"password": "own"})],
)
def test_a_preview_database_url_names_the_preview_server_without_the_backends_password(monkeypatch, server_url, password):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", "postgresql://prod@production:5433/app")
    monkeypatch.setenv("PGPASSWORD", "of-production")
    monkeypatch.setenv("GIGACHAD_PREVIEW_DATABASE_URL", server_url)

    connection = conninfo_to_dict(factory_preview._preview_database_url("gigachad_preview_x"))

    assert connection == {"user": "dev", "host": "development", "port": "5432", "dbname": "gigachad_preview_x", **password}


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
GATE_SERVER = [sys.executable, "-m", "http.server", "{port.gate}", "--bind", "127.0.0.1"]
GATE = {"name": "gate", "argv": GATE_SERVER, "ready_url": "http://127.0.0.1:{port.gate}/"}


def _reviewed_task(
    tmp_path: Path, preview: dict[str, Any], review_preview: dict[str, Any] | None = None, task_id: str = REVIEW_TASK_ID,
) -> FactoryTaskRef:
    """A task whose *preview* has a review gate, its branch checked out as the factory runs a review preview."""
    task = _task(tmp_path, {**preview, "review_gate": GATE}, task_id, review_preview)
    git(task.repo, "switch", "-q", "task")
    return task


def _review(command: str, task: FactoryTaskRef, monkeypatch, capsys) -> tuple[int, str, str]:
    """Exit code, stdout and stderr of `python -m lib.factory_preview <command>` run as factory/preview.sh runs it, polling faster."""
    monkeypatch.setattr(factory_preview, "REVIEW_POLL_SECONDS", 0.05)
    monkeypatch.chdir(task.repo)
    monkeypatch.setenv("FACTORY_TASK_ID", task.id)
    exit_code = factory_preview._main([command])
    output = capsys.readouterr()
    return exit_code, output.out, output.err


def test_a_review_start_blocks_until_every_process_answers_and_prints_the_url_on_its_own_gate_last(tmp_path, monkeypatch, capsys):
    slow_web = {**WEB, "argv": ["sh", "-c", f"sleep 0.3; exec {' '.join(SERVER)}"]}
    task = _reviewed_task(tmp_path, {**SERVED, "processes": [slow_web]})

    exit_code, stdout, _ = _review("review-start", task, monkeypatch, capsys)

    state = _state(f"review-{task.id}")
    assert exit_code == 0
    assert stdout.splitlines()[-1] == f"http://127.0.0.1:{state.ports['gate']}/app?x=1"
    assert [process.name for process in state.processes] == ["web", "gate"]
    assert all(factory_preview._responds(process.ready_url) for process in state.processes)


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
    assert all(factory_preview._is_bindable(port) for port in review.ports.values())
    assert _wait_for(task.id, "ready").state == "ready"
