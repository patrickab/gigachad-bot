from collections.abc import Callable, Iterator
import os
from pathlib import Path
import pwd
import shlex
import shutil
import signal
import socket
import subprocess
import time
from typing import Any
from uuid import uuid4

from psycopg.conninfo import make_conninfo
import pytest
import yaml

from lib.foundation.machine_settings import MachineSettings, machine_settings
from lib.previews import preview_runtime, workspace_preview
from lib.previews.preview_runtime import PreviewError
from lib.previews.workspace_preview import WorkspacePreview, forget, select, status
from tests.shell import fake_command
from tests.support.database import (
    database_exists,
    database_url_fixture,  # noqa: F401
    execute_sql,
    query_rows,
    throwaway_database,
)
from tests.support.processes import SERVE, file_server, free_ports, requires_proc, server_command, still_running

pytestmark = requires_proc

SERVER = f"exec {shlex.join(file_server('{port.web}'))}"
GATE = {"name": "gate", "argv": file_server("{port.gate}"), "ready_url": "http://127.0.0.1:{port.gate}/"}
EARLY_GATE = {**GATE, "keeps_running": True}


# Shared by the module, as each reading starts `bun`.
@pytest.fixture(scope="module")
def default_settings() -> MachineSettings:
    return machine_settings()


@pytest.fixture(autouse=True)
def previews(tmp_path, monkeypatch, default_settings) -> Path:
    """The scratch state root; no preview outlives the test."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(workspace_preview, "machine_settings", lambda: default_settings)
    monkeypatch.setattr(preview_runtime, "PREVIEW_PORTS", free_ports(12))
    root = tmp_path / "state" / "gigachad-bot" / "factory-previews"
    yield root
    _stop_all(root)


def _stop_all(root: Path) -> None:
    for directory in root.iterdir() if root.exists() else []:
        if directory.is_dir():
            preview_runtime.stop_preview(directory.name)


def _ids(url: str, table: str) -> list[int]:
    return [row_id for (row_id,) in query_rows(url, f"SELECT id FROM {table} ORDER BY id")]


@pytest.fixture
def source_url(database_url, monkeypatch, previews) -> Iterator[str]:
    """The development database of the test's previews: a row in `item` and one in `file`."""
    with throwaway_database(database_url, "gigachad_live_source") as url:
        execute_sql(url, """
            CREATE TABLE item (id int); CREATE TABLE file (id int);
            INSERT INTO item VALUES (1); INSERT INTO file VALUES (1)
        """)
        monkeypatch.setenv("GIGACHAD_PREVIEW_DATABASE_URL", url)
        yield url
        _stop_all(previews)  # their databases are dropped through this one


@pytest.fixture
def workspace_id() -> str:
    """Preview databases are server-wide: a suite running beside this one must not get the same name."""
    return f"ws{uuid4().hex[:12]}"


@pytest.fixture
def let_copies_finish(tmp_path, monkeypatch) -> Callable[[], None]:
    """Holds every copy in its dump until called."""
    released = tmp_path / "released"
    binaries = tmp_path / "bin"
    binaries.mkdir()
    script = f'while [ ! -e {released} ]; do sleep 0.05; done\nexec {shutil.which("pg_dump")} "$@"\n'
    fake_command(binaries, "pg_dump", script)
    monkeypatch.setenv("PATH", f"{binaries}{os.pathsep}{os.environ['PATH']}")
    return released.touch


def _database_name(workspace_id: str) -> str:
    return f"gigachad_preview_live-{workspace_id}"


def _copy_url(source_url: str, workspace_id: str) -> str:
    return make_conninfo(source_url, dbname=_database_name(workspace_id))


def _has_database(server_url: str, workspace_id: str) -> bool:
    return database_exists(server_url, _database_name(workspace_id))


def _copying_pid(source_url: str, workspace_id: str) -> int:
    """The copying process of the workspace's preview, once its database exists."""
    deadline = time.monotonic() + 15
    while not _has_database(source_url, workspace_id):
        assert time.monotonic() < deadline, f"no copy began: {status(workspace_id)}"
        time.sleep(0.05)
    return _process(workspace_id, workspace_preview.COPY_PROCESS).pid


def _process(workspace_id: str, name: str) -> preview_runtime.ProcessState:
    return next(process for process in _state(workspace_id).processes if process.name == name)


def _wait_until(is_met: Callable[[], bool], expected: str) -> None:
    deadline = time.monotonic() + 15
    while not is_met():
        assert time.monotonic() < deadline, f"not within 15 s: {expected}"
        time.sleep(0.05)


def _copy_section(line: str = SERVER, **live: Any) -> dict[str, Any]:
    return _section(line, database=True, live={"database": "copy", **live})


def _section(line: str, **section: Any) -> dict[str, Any]:
    """A preview section whose one process `web` runs the shell *line*."""
    web = {"name": "web", "argv": ["sh", "-c", line], "ready_url": "http://127.0.0.1:{port.web}/"}
    return {"processes": [web], "url": "http://127.0.0.1:{port.web}/app", **section}


def _workspace(tmp_path: Path, name: str, preview: dict[str, Any] | None) -> Path:
    """A worktree folder whose `factory.yaml` has *preview* as its section."""
    worktree = (tmp_path / name).resolve()
    worktree.mkdir()
    document = {"preview": preview} if preview else {"gates": []}
    (worktree / "factory.yaml").write_text(yaml.safe_dump(document))
    return worktree


@pytest.fixture
def set_warm_previews(tmp_path, monkeypatch) -> Callable[[object], None]:
    """Gives the machine a file whose only entry is `warmPreviews`, read as the app reads it."""
    monkeypatch.setattr(workspace_preview, "machine_settings", machine_settings)
    machine_file = tmp_path / "machine.yaml"
    monkeypatch.setenv("GIGACHAD_MACHINE_FILE", str(machine_file))
    return lambda count: machine_file.write_text(f"warmPreviews: {count}\n")


def _wait_for(workspace_id: str, state: str, seconds: float = 15.0) -> WorkspacePreview:
    deadline = time.monotonic() + seconds
    while (preview := status(workspace_id)) is None or preview.state != state:
        assert time.monotonic() < deadline, f"the preview did not become {state}: {preview}"
        time.sleep(0.05)
    return preview


def _state(workspace_id: str) -> workspace_preview.LiveState:
    state = workspace_preview._read(f"live-{workspace_id}")
    assert state is not None
    return state


def _pids(workspace_id: str) -> list[int]:
    return [process.pid for process in _state(workspace_id).processes]


def test_a_repository_without_a_preview_section_selects_to_none(tmp_path):
    worktree = _workspace(tmp_path, "plain", None)

    assert select("ws-plain", tmp_path / "repo", worktree) is None
    assert status("ws-plain") is None


def test_the_processes_start_in_the_worktree_with_the_live_variants(tmp_path):
    line = f'echo "cwd=$PWD worktree={{worktree_path}} repo={{repo_path}}" > started; {SERVER}'
    live = {"setup": [["sh", "-c", "echo live > setup-ran"]], "argv": {"web": ["sh", "-c", line]}}
    worktree = _workspace(tmp_path, "worktree", _section("exit 3", setup=[["false"]], live=live))
    repo = (tmp_path / "repo").resolve()

    started = select("ws-live", repo, worktree)

    port = _state("ws-live").ports["web"]
    gate_url = f"{preview_runtime.preview_gate_url()}/app"
    assert started == WorkspacePreview(
        state="starting", url=gate_url, agent_url=f"http://127.0.0.1:{port}/app", error=None, app=False,
    )
    assert _wait_for("ws-live", "ready").url == gate_url
    assert (worktree / "setup-ran").read_text() == "live\n"
    assert (worktree / "started").read_text() == f"cwd={worktree} worktree={worktree} repo={repo}\n"


def test_the_third_selection_stops_its_repositorys_least_recently_selected_preview_only(tmp_path):
    section = _section("exec sleep 30")
    other = tmp_path / "other-repo"
    select("ws-b1", other, _workspace(tmp_path, "b1", section))
    for name in ("a1", "a2", "a3"):
        select(f"ws-{name}", tmp_path / "repo", _workspace(tmp_path, name, section))

    states = {name: status(f"ws-{name}").state for name in ("a1", "a2", "a3", "b1")}

    assert states == {"a1": "stopped", "a2": "starting", "a3": "starting", "b1": "starting"}


def test_with_no_warm_previews_only_the_selected_one_runs(tmp_path, set_warm_previews):
    section = _section("exec sleep 30")
    names = ("a1", "a2", "a3")
    for name in names[:2]:
        select(f"ws-{name}", tmp_path / "repo", _workspace(tmp_path, name, section))
    set_warm_previews(0)

    select("ws-a3", tmp_path / "repo", _workspace(tmp_path, "a3", section))

    assert [status(f"ws-{name}").state for name in names] == ["stopped", "stopped", "starting"]


def test_a_refused_machine_file_fails_the_selection_and_leaves_every_preview_as_it_is(tmp_path, set_warm_previews):
    section = _section("exec sleep 30")
    select("ws-a1", tmp_path / "repo", _workspace(tmp_path, "a1", section))
    set_warm_previews("many")

    with pytest.raises(PreviewError, match=r"machine\.yaml: warmPreviews: "):
        select("ws-a2", tmp_path / "repo", _workspace(tmp_path, "a2", section))

    assert (status("ws-a1").state, status("ws-a2")) == ("starting", None)


def test_a_running_preview_without_a_gate_address_reads_failed_until_the_address_resolves(tmp_path, monkeypatch):
    def refuse_gate_url() -> str:
        raise PreviewError("machine.yaml: cores: is refused")

    select("ws-gate", tmp_path / "repo", _workspace(tmp_path, "gate", _section(SERVER)))
    ready = _wait_for("ws-gate", "ready")

    with monkeypatch.context() as patch:
        patch.setattr(preview_runtime, "preview_gate_url", refuse_gate_url)
        without_address = status("ws-gate")

    assert (without_address.state, without_address.url) == ("failed", None)
    assert without_address.error == "machine.yaml: cores: is refused"
    assert status("ws-gate") == ready


def test_a_stopped_preview_keeps_its_ports_and_agent_address_and_starts_again_on_them(tmp_path, set_warm_previews):
    set_warm_previews(1)
    section = _section(SERVER, review_gate=GATE)
    repo = tmp_path / "repo"
    first = select("ws-first", repo, _workspace(tmp_path, "first", section))
    ports, pids = _state("ws-first").ports, _pids("ws-first")
    assert first.agent_url == f"http://127.0.0.1:{ports['gate']}/app"

    select("ws-second", repo, _workspace(tmp_path, "second", section))

    stopped = status("ws-first")
    assert (stopped.state, stopped.url, stopped.agent_url) == ("stopped", None, first.agent_url)
    assert still_running(pids, 5) == []
    assert _state("ws-first").ports == ports

    again = select("ws-first", repo, tmp_path / "first")

    assert (again.state, again.agent_url) == ("starting", first.agent_url)
    assert _state("ws-first").ports == ports
    assert _wait_for("ws-first", "ready").agent_url == first.agent_url
    assert status("ws-second").state == "stopped"


def test_a_preview_whose_process_died_after_ready_restarts_on_the_next_status_with_the_crashs_error(tmp_path):
    select("ws-crash", tmp_path / "repo", _workspace(tmp_path, "crash", _section(f"echo serving; {SERVER}")))
    _wait_for("ws-crash", "ready")
    [pid] = _pids("ws-crash")

    os.killpg(pid, signal.SIGKILL)
    assert still_running([pid], 5) == []

    restarted = status("ws-crash")
    assert restarted.state in ("starting", "ready")
    assert restarted.error == "The preview process web is not running:\nserving"
    assert _pids("ws-crash") != [pid]
    assert _wait_for("ws-crash", "ready").error == restarted.error


def test_a_preview_that_failed_before_ready_stays_failed_until_selected(tmp_path):
    # Fails on its first run only: the marker it leaves in the worktree lets the second one serve.
    line = f"if [ -e marker ]; then {SERVER}; fi; touch marker; echo broken >&2; exit 3"
    worktree = _workspace(tmp_path, "flaky", _section(line))
    select("ws-flaky", tmp_path / "repo", worktree)

    failed = _wait_for("ws-flaky", "failed")
    pids = _pids("ws-flaky")

    assert failed.error == "The preview process web is not running:\nbroken"
    assert status("ws-flaky").state == "failed"
    assert _pids("ws-flaky") == pids

    assert select("ws-flaky", tmp_path / "repo", worktree).state == "starting"
    assert _wait_for("ws-flaky", "ready").error is None


def test_forget_frees_ports_and_state_and_may_run_again(tmp_path, previews):
    select("ws-gone", tmp_path / "repo", _workspace(tmp_path, "gone", _section(SERVER)))
    state = _state("ws-gone")

    forget("ws-gone")
    forget("ws-gone")

    assert status("ws-gone") is None
    assert not (previews / "live-ws-gone").exists()
    assert still_running([process.pid for process in state.processes], 5) == []
    assert all(preview_runtime._is_bindable(port) for port in state.ports.values())


def test_forget_drops_the_previews_database_which_a_stop_keeps(
    tmp_path, monkeypatch, database_url, set_warm_previews, workspace_id,
):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", database_url)
    set_warm_previews(1)
    section = _section("exec sleep 30", database=True)

    select(workspace_id, tmp_path / "repo", _workspace(tmp_path, "db", section))
    select(f"{workspace_id}-next", tmp_path / "repo", _workspace(tmp_path, "next", _section("exec sleep 30")))

    assert status(workspace_id).state == "stopped"
    assert _has_database(database_url, workspace_id)

    forget(workspace_id)

    assert not _has_database(database_url, workspace_id)


def test_a_copy_has_the_sources_rows_but_those_of_a_left_out_table_and_a_stop_drops_it_for_a_new_one(
    tmp_path, set_warm_previews, source_url, workspace_id,
):
    set_warm_previews(1)
    worktree = _workspace(tmp_path, "copy", _copy_section(without_rows=["file"]))
    first = select(workspace_id, tmp_path / "repo", worktree)
    assert first.state == "starting"
    _wait_for(workspace_id, "ready")
    ports = _state(workspace_id).ports
    copy_url = _copy_url(source_url, workspace_id)
    assert (_ids(copy_url, "item"), _ids(copy_url, "file")) == ([1], [])

    select("ws-next", tmp_path / "repo", _workspace(tmp_path, "next", _section("exec sleep 30")))

    assert status(workspace_id).state == "stopped"
    assert not _has_database(source_url, workspace_id)

    execute_sql(source_url, "INSERT INTO item VALUES (2)")
    select(workspace_id, tmp_path / "repo", worktree)

    assert _wait_for(workspace_id, "ready").agent_url == first.agent_url
    assert _state(workspace_id).ports == ports
    assert _ids(copy_url, "item") == [1, 2]


def test_a_crash_restart_keeps_the_copy_with_the_rows_written_in_the_preview(tmp_path, source_url, workspace_id):
    select(workspace_id, tmp_path / "repo", _workspace(tmp_path, "copy", _copy_section()))
    _wait_for(workspace_id, "ready")
    copy_url = _copy_url(source_url, workspace_id)
    execute_sql(copy_url, "INSERT INTO item VALUES (7)")
    [pid] = _pids(workspace_id)

    os.killpg(pid, signal.SIGKILL)
    assert still_running([pid], 5) == []

    assert status(workspace_id).state in ("starting", "ready")
    _wait_for(workspace_id, "ready")
    assert _pids(workspace_id) != [pid]
    assert _ids(copy_url, "item") == [1, 7]


def test_a_failed_copy_reads_failed_with_its_error_and_leaves_no_database(tmp_path, source_url, workspace_id):
    worktree = _workspace(tmp_path, "copy", _copy_section(without_rows=["no_such_table"]))
    first = select(workspace_id, tmp_path / "repo", worktree)

    failed = _wait_for(workspace_id, "failed")

    assert "no_such_table" in failed.error
    assert failed.agent_url == first.agent_url
    assert not _has_database(source_url, workspace_id)


def test_a_copy_whose_process_was_killed_reads_failed_leaves_nothing_and_can_be_selected_again(
    tmp_path, source_url, workspace_id, let_copies_finish,
):
    worktree = _workspace(tmp_path, "copy", _copy_section())
    select(workspace_id, tmp_path / "repo", worktree)
    pid = _copying_pid(source_url, workspace_id)

    os.kill(pid, signal.SIGKILL)  # only the process itself: its `pg_dump` and `pg_restore` run on
    assert still_running([pid], 5) == []

    failed = status(workspace_id)
    assert (failed.state, failed.url) == ("failed", None)
    assert failed.error
    assert pid not in preview_runtime._running_groups()
    assert not _has_database(source_url, workspace_id)

    let_copies_finish()
    assert select(workspace_id, tmp_path / "repo", worktree).state == "starting"
    assert _wait_for(workspace_id, "ready").error is None


def test_a_group_whose_leader_is_gone_runs_until_its_last_process_ends():
    leader = subprocess.Popen(["sh", "-c", "sleep 30 & echo $!"], start_new_session=True, stdout=subprocess.PIPE, text=True)
    member = int(leader.stdout.readline())
    leader.wait()

    assert not preview_runtime.wait_until_gone([leader.pid], 0.1)
    os.kill(member, signal.SIGKILL)
    assert preview_runtime.wait_until_gone([leader.pid], 5)


def test_forget_during_a_copy_leaves_neither_process_nor_database(
    tmp_path, source_url, workspace_id, let_copies_finish,
):
    select(workspace_id, tmp_path / "repo", _workspace(tmp_path, "copy", _copy_section()))
    pid = _copying_pid(source_url, workspace_id)

    forget(workspace_id)

    assert status(workspace_id) is None
    assert pid not in preview_runtime._running_groups()
    assert not _has_database(source_url, workspace_id)


def test_only_a_process_that_keeps_running_starts_before_the_copy_is_complete(
    tmp_path, source_url, workspace_id, let_copies_finish,
):
    worktree = _workspace(tmp_path, "copy", _copy_section(f"touch web-started; {SERVER}") | {"review_gate": EARLY_GATE})
    select(workspace_id, tmp_path / "repo", worktree)
    _copying_pid(source_url, workspace_id)

    gate_url = _process(workspace_id, "gate").ready_url
    _wait_until(lambda: preview_runtime.responds(gate_url), "the gate answers")
    assert not (worktree / "web-started").exists()
    assert status(workspace_id).state == "starting"

    let_copies_finish()
    _wait_for(workspace_id, "ready")
    assert (worktree / "web-started").exists()


def test_the_page_is_requested_during_the_copy(tmp_path, source_url, workspace_id, let_copies_finish):
    log_requests = f"{SERVE}\nserve(sys.argv[1], lambda path: print(path, flush=True) or b'page')"
    gate = {**EARLY_GATE, "argv": server_command(log_requests, "{port.gate}")}
    section = _copy_section() | {"review_gate": gate, "url": "http://127.0.0.1:{port.gate}/page"}
    select(workspace_id, tmp_path / "repo", _workspace(tmp_path, "copy", section))
    _copying_pid(source_url, workspace_id)

    log = Path(_process(workspace_id, "gate").log)
    _wait_until(lambda: "/page" in log.read_text(), "the page is requested")


@pytest.mark.parametrize("end", [workspace_preview.stop, forget], ids=["stop", "forget"])
def test_ending_a_preview_during_its_copy_leaves_neither_an_early_process_nor_a_database(
    tmp_path, source_url, workspace_id, let_copies_finish, end,
):
    section = _copy_section() | {"review_gate": EARLY_GATE}
    select(workspace_id, tmp_path / "repo", _workspace(tmp_path, "copy", section))
    _copying_pid(source_url, workspace_id)
    pids = _pids(workspace_id)
    assert len(pids) == 2

    end(workspace_id)

    assert preview_runtime._running_groups().isdisjoint(pids)
    assert not _has_database(source_url, workspace_id)


def test_an_early_process_that_dies_during_the_copy_fails_the_preview_with_its_error(
    tmp_path, source_url, workspace_id, let_copies_finish,
):
    gate = {**EARLY_GATE, "argv": ["sh", "-c", "while [ ! -e break ]; do sleep 0.05; done; echo broken >&2; exit 3"]}
    worktree = _workspace(tmp_path, "copy", _copy_section() | {"review_gate": gate})
    select(workspace_id, tmp_path / "repo", worktree)
    copying_pid = _copying_pid(source_url, workspace_id)

    (worktree / "break").touch()

    assert _wait_for(workspace_id, "failed").error == "The preview process gate is not running:\nbroken"
    assert copying_pid not in preview_runtime._running_groups()
    assert not _has_database(source_url, workspace_id)


def test_the_warm_set_ends_a_running_copy(tmp_path, set_warm_previews, source_url, workspace_id, let_copies_finish):
    set_warm_previews(1)
    select(workspace_id, tmp_path / "repo", _workspace(tmp_path, "copy", _copy_section()))
    pid = _copying_pid(source_url, workspace_id)

    select("ws-next", tmp_path / "repo", _workspace(tmp_path, "next", _section("exec sleep 30")))

    assert status(workspace_id).state == "stopped"
    assert pid not in preview_runtime._running_groups()
    assert not _has_database(source_url, workspace_id)


def test_a_repeated_selection_keeps_the_running_copy_however_long_it_takes(
    tmp_path, source_url, workspace_id, let_copies_finish,
):
    worktree = _workspace(tmp_path, "copy", _copy_section())
    select(workspace_id, tmp_path / "repo", worktree)
    pid = _copying_pid(source_url, workspace_id)
    state = _state(workspace_id)
    state.started_at -= 2 * state.ready_timeout_s
    preview_runtime.write_state(state)
    execute_sql(source_url, "INSERT INTO item VALUES (2)")

    assert select(workspace_id, tmp_path / "repo", worktree).state == "starting"
    assert _pids(workspace_id) == [pid]
    assert _state(workspace_id).selected_at > state.selected_at

    let_copies_finish()
    _wait_for(workspace_id, "ready")
    assert _ids(_copy_url(source_url, workspace_id), "item") == [1, 2]


def test_the_live_env_overrides_the_sections_and_user_is_the_login_name(tmp_path):
    line = f'echo "$KEPT $REPLACED [$EMPTIED] $LOGIN" > environment; {SERVER}'
    env = {"KEPT": "kept", "REPLACED": "section", "EMPTIED": "section"}
    live = {"env": {"REPLACED": "live", "EMPTIED": "", "LOGIN": "{user}"}}
    worktree = _workspace(tmp_path, "env", _section(line, env=env, live=live))

    select("ws-env", tmp_path / "repo", worktree)
    _wait_for("ws-env", "ready")

    login = pwd.getpwuid(os.getuid()).pw_name
    assert (worktree / "environment").read_text() == f"kept live [] {login}\n"


@pytest.mark.parametrize(
    "section",
    [{"live": {"database": "copy"}}, {"database": True, "live": {"without_rows": ["file"]}}],
    ids=["copy without a database", "left-out tables without a copy"],
)
def test_an_inconsistent_live_database_is_refused(tmp_path, section):
    worktree = _workspace(tmp_path, "invalid", _section("exec sleep 30", **section))

    with pytest.raises(preview_runtime.PreviewError, match="is invalid"):
        select("ws-invalid", tmp_path / "repo", worktree)


@pytest.mark.parametrize(("section", "app"), [({"app": True}, True), ({"app": False}, False), ({}, False)])
def test_the_app_flag_follows_the_section(tmp_path, section, app):
    worktree = _workspace(tmp_path, "app", _section("exec sleep 30", **section))

    assert select("ws-app", tmp_path / "repo", worktree).app is app


def _make_idle(workspace_id: str) -> None:
    state = _state(workspace_id)
    state.selected_at -= workspace_preview.IDLE_SECONDS + 1
    preview_runtime.write_state(state)


def test_a_host_that_never_had_a_preview_has_no_idle_one():
    assert workspace_preview.stop_idle() == 0


def test_an_idle_preview_stops_and_the_next_selection_starts_it_again(tmp_path):
    worktree = _workspace(tmp_path, "ws1", _section(SERVER))
    select("ws1", tmp_path, worktree)
    _wait_for("ws1", "ready")
    assert workspace_preview.stop_idle() == 0
    _make_idle("ws1")
    pids = _pids("ws1")
    assert workspace_preview.stop_idle() == 1
    assert status("ws1").state == "stopped"
    assert not still_running(pids, 5)
    select("ws1", tmp_path, worktree)
    _wait_for("ws1", "ready")


def test_a_prepared_preview_has_its_address_and_runs_nothing_until_selected(tmp_path):
    worktree = _workspace(tmp_path, "ws1", _section(SERVER))
    prepared = workspace_preview.prepare("ws1", tmp_path, worktree)
    assert (prepared.state, _pids("ws1")) == ("stopped", [])
    assert workspace_preview.keep("ws1").state == "stopped"
    assert select("ws1", tmp_path, worktree).agent_url == prepared.agent_url
    _wait_for("ws1", "ready")
    assert workspace_preview.prepare("ws1", tmp_path, worktree).state == "ready"


def test_a_kept_preview_is_not_idle_and_a_stopped_one_stays_stopped(tmp_path):
    worktree = _workspace(tmp_path, "ws1", _section(SERVER))
    select("ws1", tmp_path, worktree)
    _wait_for("ws1", "ready")
    _make_idle("ws1")
    workspace_preview.keep("ws1")
    assert workspace_preview.stop_idle() == 0
    pids = _pids("ws1")
    assert workspace_preview.stop("ws1").state == "stopped"
    assert not still_running(pids, 5)
    assert workspace_preview.keep("ws1").state == "stopped"


def test_only_the_previews_own_address_starts_it_for_the_agent(tmp_path):
    worktree = _workspace(tmp_path, "ws1", _section(SERVER))
    assert workspace_preview.open_for_agent("ws1", tmp_path, worktree, "http://127.0.0.1:1/") is None
    url = workspace_preview.prepare("ws1", tmp_path, worktree).agent_url
    assert workspace_preview.open_for_agent("ws1", tmp_path, worktree, "http://127.0.0.1:1/") is None
    assert status("ws1").state == "stopped"
    address = url.replace("127.0.0.1", "localhost") + "/page"
    assert workspace_preview.open_for_agent("ws1", tmp_path, worktree, address) is None
    assert status("ws1").state == "ready"


def test_the_agent_learns_why_the_preview_does_not_start(tmp_path):
    worktree = _workspace(tmp_path, "ws1", _section("echo broken >&2; exit 3"))
    url = workspace_preview.prepare("ws1", tmp_path, worktree).agent_url
    assert "broken" in workspace_preview.open_for_agent("ws1", tmp_path, worktree, url)


@pytest.fixture
def probed_urls(monkeypatch) -> list[str]:
    """The URLs of the HTTP probes made from now on."""
    urls: list[str] = []
    responds = preview_runtime.responds
    monkeypatch.setattr(preview_runtime, "responds", lambda url: urls.append(url) or responds(url))
    return urls


def test_a_ready_preview_is_probed_no_more_and_not_ready_once_a_process_ended(tmp_path, probed_urls):
    served_once = f"[ -e served ] && exec sleep 30; touch served; {SERVER}"
    select("ws1", tmp_path, _workspace(tmp_path, "ws1", _section(served_once, review_gate=GATE)))
    _wait_for("ws1", "ready")
    assert probed_urls
    probed_urls.clear()

    assert status("ws1").state == "ready"
    assert probed_urls == []

    pid = _pids("ws1")[0]
    os.killpg(pid, signal.SIGKILL)
    assert still_running([pid], 5) == []

    assert status("ws1").state == "starting"
    assert probed_urls


def test_the_agent_waits_for_a_ready_preview_that_no_longer_answers(tmp_path, monkeypatch):
    worktree = _workspace(tmp_path, "ws1", _section(SERVER))
    url = select("ws1", tmp_path, worktree).agent_url
    _wait_for("ws1", "ready")
    monkeypatch.setattr(preview_runtime, "READY_REQUEST_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(workspace_preview, "OPEN_WAIT_SECONDS", 0.0)
    [pid] = _pids("ws1")

    os.killpg(pid, signal.SIGSTOP)
    try:
        assert status("ws1").state == "ready"
        assert "still starting" in workspace_preview.open_for_agent("ws1", tmp_path, worktree, url)
    finally:
        os.killpg(pid, signal.SIGCONT)


def test_stopping_leaves_a_preview_an_agents_browser_has_open_running(tmp_path):
    worktree = _workspace(tmp_path, "ws1", _section(SERVER, review_gate=GATE))
    select("ws1", tmp_path, worktree)
    _wait_for("ws1", "ready")
    port = int(_state("ws1").review_url.split(":")[2].split("/")[0])
    with socket.create_connection(("127.0.0.1", port)):
        assert workspace_preview.stop("ws1").state == "ready"
    deadline = time.monotonic() + 5
    while workspace_preview.stop("ws1").state != "stopped":
        assert time.monotonic() < deadline
        time.sleep(0.1)


def test_stopping_ends_a_starting_preview_whose_gate_holds_a_connection(tmp_path):
    worktree = _workspace(tmp_path, "ws1", _section("exec sleep 60", review_gate=GATE))
    select("ws1", tmp_path, worktree)
    port = int(_state("ws1").review_url.split(":")[2].split("/")[0])
    deadline = time.monotonic() + 10
    while True:
        try:
            probe = socket.create_connection(("127.0.0.1", port))
            break
        except ConnectionRefusedError:
            assert time.monotonic() < deadline
            time.sleep(0.05)
    with probe:
        assert status("ws1").state == "starting"
        assert workspace_preview.stop("ws1").state == "stopped"


def test_an_idle_preview_an_agents_browser_has_open_keeps_running(tmp_path):
    worktree = _workspace(tmp_path, "ws1", _section(SERVER, review_gate=GATE))
    select("ws1", tmp_path, worktree)
    _wait_for("ws1", "ready")
    _make_idle("ws1")
    port = int(_state("ws1").review_url.split(":")[2].split("/")[0])
    with socket.create_connection(("127.0.0.1", port)):
        assert workspace_preview.stop_idle() == 0
    assert status("ws1").state == "ready"
