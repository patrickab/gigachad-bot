"""A workspace's live preview runs in its worktree, keeps its ports while stopped, restarts after a crash and is forgotten clean.

- A workspace is a scratch folder with a `factory.yaml`, its processes `python -m http.server` or a shell line
- State goes to a scratch `XDG_STATE_HOME`, ports come from a few free ones instead of 8100-8199, and whatever a test
  leaves running is forgotten after it
- The database test needs the test database (`POSTGRES_TEST_DATABASE_URL`), without one it skips
"""

import os
from pathlib import Path
import signal
import socket
import sys
import time
from typing import Any
from uuid import uuid4

import psycopg
import pytest
import yaml

from lib import factory_preview, workspace_preview
from lib.workspace_preview import WorkspacePreview, forget, select, status
from tests.conftest import requires_proc, still_running

pytestmark = requires_proc

SERVER = f"exec {sys.executable} -m http.server {{port.web}} --bind 127.0.0.1"
GATE = {
    "name": "gate",
    "argv": [sys.executable, "-m", "http.server", "{port.gate}", "--bind", "127.0.0.1"],
    "ready_url": "http://127.0.0.1:{port.gate}/",
}


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(autouse=True)
def previews(tmp_path, monkeypatch) -> Path:
    """The scratch state root. Previews take ports from twelve free ones, and none outlives the test."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    first = _free_port()
    monkeypatch.setattr(factory_preview, "PREVIEW_PORTS", range(first, first + 12))
    root = tmp_path / "state" / "gigachad-bot" / "factory-previews"
    yield root
    for directory in root.iterdir() if root.exists() else []:
        if directory.is_dir():
            factory_preview.stop_preview(directory.name)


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
    gate_url = f"{factory_preview.preview_gate_url()}/app"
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


def test_a_stopped_preview_keeps_its_ports_and_agent_address_and_starts_again_on_them(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_preview, "WARM_PREVIEWS_PER_REPOSITORY", 1)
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
    assert restarted.error.startswith("The preview process web is not running:\nserving\n")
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
    assert all(factory_preview._is_bindable(port) for port in state.ports.values())


def test_forget_drops_the_previews_database_which_a_stop_keeps(tmp_path, monkeypatch, database_url):
    monkeypatch.setenv("GIGACHAD_DATABASE_URL", database_url)
    monkeypatch.setattr(workspace_preview, "WARM_PREVIEWS_PER_REPOSITORY", 1)
    # Preview databases are server-wide: a suite running beside this one must not get the same name.
    workspace_id = f"ws{uuid4().hex[:12]}"
    name = f"gigachad_preview_live-{workspace_id}"
    section = _section("exec sleep 30", database=True)

    def exists() -> bool:
        with psycopg.connect(database_url) as connection:
            return connection.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone() is not None

    select(workspace_id, tmp_path / "repo", _workspace(tmp_path, "db", section))
    select(f"{workspace_id}-next", tmp_path / "repo", _workspace(tmp_path, "next", _section("exec sleep 30")))

    assert status(workspace_id).state == "stopped"
    assert exists()

    forget(workspace_id)

    assert not exists()


@pytest.mark.parametrize(("section", "app"), [({"app": True}, True), ({"app": False}, False), ({}, False)])
def test_the_app_flag_follows_the_section(tmp_path, section, app):
    worktree = _workspace(tmp_path, "app", _section("exec sleep 30", **section))

    assert select("ws-app", tmp_path / "repo", worktree).app is app
