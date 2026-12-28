import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import MagicMock

import httpx
import pytest
from starlette.websockets import WebSocketDisconnect

from backend.identity import get_request_identity
from backend.routes import plugins as plugin_routes
from backend.routes import projects as project_routes
from backend.routes import tool_server
from backend.routes.deps import get_project_store
from backend.routes.plugins import project_directory
from lib.foundation.upstream import UpstreamUnavailable
from lib.host_programs import plugin_service, plugins
from lib.host_programs.plugin_service import RemotePluginHost
from lib.host_programs.plugins import PluginFailed, PluginHost, PluginNotFound
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

EVENT_TIMEOUT_SECONDS = 10
SRC = Path(__file__).resolve().parent.parent / "src"
HOST_PROGRAMS = SRC / "lib" / "host_programs"

SERVER = '''
from dataclasses import dataclass
from pathlib import Path
import os
from gigachad_plugin import action, changed, data, project

print("loading prints are no protocol")

@dataclass
class Run:
    name: str
    loss: float

@action(watch="runs/**/state.json")
def runs(prefix: str = ""):
    """The runs."""
    found = sorted(path.parent.name for path in project.glob("runs/**/state.json"))
    return [Run(name, float("nan")) for name in found if name.startswith(prefix)]

@action
def note(text: str):
    (data / "note.txt").write_text(text)
    changed()

@action
async def cwd():
    return Path.cwd()

@action
def broken():
    raise ValueError("no such run")

@action
def die():
    os.write(2, b"last words")
    os._exit(3)
'''


@pytest.fixture
def project(tmp_path) -> Path:
    folder = tmp_path / "frog"
    (folder / "runs" / "a").mkdir(parents=True)
    (folder / "runs" / "a" / "state.json").write_text("{}")
    return folder


@pytest.fixture
def folder(tmp_path, monkeypatch) -> Path:
    """The folder of the plugin `frog/lab`, which has a server."""
    monkeypatch.setenv("GIGACHAD_PLUGINS_DIR", str(tmp_path / "plugins"))
    folder = tmp_path / "plugins" / "frog" / "lab"
    folder.mkdir(parents=True)
    (folder / "plugin.json").write_text(json.dumps({"title": "Lab", "description": "Runs"}))
    (folder / "server.py").write_text(SERVER)
    return folder


def with_host(use):
    """Run `use(host)` on a fresh host that is closed afterwards."""

    async def main():
        host = PluginHost()
        try:
            async with asyncio.timeout(30):  # a call that is never answered would hang the test
                return await use(host)
        finally:
            await host.close()

    return asyncio.run(main())


async def until(is_met):
    while not is_met():
        await asyncio.sleep(0.02)


def lab():
    return plugins.get_plugin("frog", "lab")


def test_listing_reads_manifests_only(folder):
    (folder / "server.py").write_text("raise SystemExit")
    broken = folder.with_name("broken")
    broken.mkdir()
    (broken / "plugin.json").write_text("{")
    folder.with_name("no-manifest").mkdir()
    found = plugins.all_plugins()["frog"]
    assert [plugin.name for plugin in found] == ["broken", "lab"]
    assert found[0].error is not None and found[1].error is None


@pytest.mark.parametrize("project_slug", ["..", "../frog", "", "."])
def test_a_slug_cannot_leave_the_plugins_folder(folder, project_slug):
    with pytest.raises(PluginNotFound):
        plugins.get_plugin(project_slug, "lab")


def test_actions_run_in_the_project_and_answer_json(folder, project):
    async def use(host):
        described = await host.actions(lab(), project)
        return described, await host.call(lab(), project, "runs", {"prefix": "a"}), await host.call(lab(), project, "cwd", {})

    described, runs, cwd = with_host(use)
    assert described[0]["signature"] == "runs(prefix: str = '')"
    assert described[0]["description"] == "The runs."
    assert runs == [{"name": "a", "loss": None}]
    assert cwd == str(project)


def test_a_failing_action_names_the_error_and_the_server_goes_on(folder, project):
    async def use(host):
        with pytest.raises(PluginFailed, match=r"ValueError: no such run \(server.py, line \d+\)"):
            await host.call(lab(), project, "broken", {})
        with pytest.raises(PluginFailed, match="unexpected keyword argument"):
            await host.call(lab(), project, "runs", {"nope": 1})
        with pytest.raises(PluginFailed, match="No action 'nope'"):
            await host.call(lab(), project, "nope", {})
        return await host.call(lab(), project, "runs", {})

    assert len(with_host(use)) == 1


def test_a_dead_server_fails_the_call_with_its_last_output_and_starts_again(folder, project):
    async def use(host):
        with pytest.raises(PluginFailed, match="last words"):
            await host.call(lab(), project, "die", {})
        return await host.call(lab(), project, "runs", {})

    assert len(with_host(use)) == 1


def test_a_server_that_does_not_load_shows_its_traceback(folder, project):
    (folder / "server.py").write_text("import missing_module")
    with pytest.raises(PluginFailed, match="No module named 'missing_module'"):
        with_host(lambda host: host.actions(lab(), project))


def test_a_server_that_reports_changes_while_loading_starts(folder, project):
    (folder / "server.py").write_text(SERVER + "\nchanged()\nchanged()\n")
    assert len(with_host(lambda host: host.call(lab(), project, "runs", {}))) == 1


def test_open_pages_hear_of_watched_files_the_server_and_edits(folder, project):
    async def use(host):
        events: asyncio.Queue[str] = asyncio.Queue()

        async def next_event():
            return await asyncio.wait_for(events.get(), EVENT_TIMEOUT_SECONDS)

        async with host.page(lab(), project, events.put):
            await host.call(lab(), project, "note", {"text": "x"})
            assert await next_event() == "changed"
            (project / "runs" / "a" / "other.txt").write_text("not watched")
            (project / "runs" / "a" / "state.json").write_text('{"step": 1}')
            assert await next_event() == "changed"
            assert events.empty()
            (folder / "server.py").write_text(SERVER + "\n@action\ndef added(): return 1\n")
            assert await next_event() == "reload"
            assert await host.call(lab(), project, "added", {}) == 1

    with_host(use)


def test_a_page_that_fails_to_take_an_event_keeps_it_from_no_other(folder, project):
    async def use(host):
        failed: list[str] = []
        heard: asyncio.Queue[str] = asyncio.Queue()

        def page_listener():
            async def listener(event):
                # Pages are told in no fixed order, so whichever is told first fails
                if not failed:
                    failed.append(event)
                    raise ConnectionError("the page is gone")
                heard.put_nowait(event)

            return listener

        async with host.page(lab(), project, page_listener()), host.page(lab(), project, page_listener()):
            await host.call(lab(), project, "note", {"text": "x"})
            assert await asyncio.wait_for(heard.get(), EVENT_TIMEOUT_SECONDS) == "changed"
            assert failed == ["changed"]

    with_host(use)


def test_the_server_stops_once_unused(folder, project, monkeypatch):
    monkeypatch.setattr(plugins, "IDLE_SECONDS", 0.1)

    async def use(host):
        await host.actions(lab(), project)
        server = host._running["frog", "lab"].server
        await until(lambda: not host._running and not server.is_running)

    with_host(use)


@pytest.mark.parametrize(
    ("path", "pattern", "is_match"),
    [
        ("runs/a/b/state.json", "runs/**/state.json", True),
        ("runs/state.json", "runs/**/state.json", True),
        ("runs/a/state.yaml", "runs/**/state.json", False),
        ("runs/a/x.json", "runs/*/*.json", True),
        ("runs/a/b/x.json", "runs/*/*.json", False),
    ],
)
def test_globs(path, pattern, is_match):
    assert plugins.glob_matches(Path(path), pattern) is is_match


def test_a_folder_belongs_to_the_linked_project_or_the_unlinked_one_of_its_name():
    states = [("frog", {}), ("lab", {"linked_root": "/git/frog"}), ("other", {"linked_root": "/git/other"})]
    assert plugins.projects_of_folder(states, Path("/git/frog")) == ["frog", "lab"]
    assert plugins.projects_of_folder([("frog", {"linked_root": "/elsewhere"})], Path("/git/frog")) == []


def test_plugins_follow_a_renamed_project(folder):
    plugins.move_project("frog", "toad")
    assert [plugin.name for plugin in plugins.project_plugins("toad")] == ["lab"]
    plugins.move_project("missing", "other")


@pytest.mark.skipif(shutil.which("bun") is None, reason="needs bun")
def test_pages_compile_or_name_the_error(folder):
    (folder / "page.tsx").write_text('import { Table } from "gigachad"\nexport default () => <Table rows={[]} />')
    assert 'require("gigachad")' in plugins.read_page(lab()).source
    (folder / "page.tsx").write_text("const x = <")
    with pytest.raises(PluginFailed, match=r"page\.tsx:1"):
        plugins.read_page(lab())


def _client(project, has_host_access=True):
    overrides = {get_request_identity: request_identity(has_host_access), project_directory: project}
    return route_client(plugin_routes.router, overrides=overrides)


def test_routes(folder, project, monkeypatch):
    (folder / "page.html").write_text("<p>hi</p>")
    with _client(project) as client:
        monkeypatch.setattr(plugins, "host", PluginHost())
        assert client.get("/api/plugins").json()["projects"]["frog"][0]["title"] == "Lab"
        assert client.get("/api/plugins/frog/lab/page").json() == {"kind": "html", "source": "<p>hi</p>"}
        headers = {"Origin": "http://testserver"}
        monkeypatch.setattr("backend.websocket_origin.is_trusted_origin", lambda origin: origin == headers["Origin"])
        runs = client.post("/api/plugins/frog/lab/actions/runs", json={"input": {}}, headers=headers)
        assert runs.json() == {"result": [{"name": "a", "loss": None}]}
        failed = client.post("/api/plugins/frog/lab/actions/broken", json={}, headers=headers)
        assert (failed.status_code, "no such run" in failed.json()["detail"]) == (422, True)
        assert client.get("/api/plugins/frog/none/page").status_code == 404
        assert client.post("/api/plugins/frog/lab/actions/runs", json={}, headers={"Origin": "http://evil"}).status_code == 403
        client.portal.call(plugins.host.close)


def test_routes_need_host_access(folder, project):
    client = _client(project, has_host_access=False)
    assert client.get("/api/plugins").status_code == 403


def test_agents_reach_the_plugins_of_their_workspace(folder, project, monkeypatch, tmp_path):
    token = tmp_path / "token"
    token.write_text("t")
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(token))
    monkeypatch.setattr(tool_server, "get_postgres_pool", lambda: None)
    monkeypatch.setattr(tool_server, "project_states", lambda _pool, slugs: [(slug, {}) for slug in slugs])
    client = route_client(tool_server.router)
    client.headers["Authorization"] = "Bearer t"
    with client:
        monkeypatch.setattr(plugins, "host", PluginHost())
        prefix, here = "/api/internal/tools/plugins", {"workspace": str(project)}
        assert client.get(prefix, params=here).json()["plugins"][0]["plugin"] == "lab"
        assert client.get(prefix, params={"workspace": str(tmp_path)}).json() == {"plugins": []}
        listed = client.get(f"{prefix}/actions", params=here).json()["plugins"][0]
        assert "runs" in [action["name"] for action in listed["actions"]]
        called = client.post(f"{prefix}/call", json={**here, "plugin": "lab", "action": "runs", "input": {}})
        assert called.json() == {"result": [{"name": "a", "loss": None}]}
        assert client.post(f"{prefix}/call", json={**here, "plugin": "x", "action": "runs"}).status_code == 404
        client.portal.call(plugins.host.close)


def test_the_live_socket_reports_changes_and_refuses_others(folder, project, monkeypatch):
    monkeypatch.setattr("backend.websocket_origin.is_trusted_origin", lambda origin: origin == "http://testserver")
    path, headers = "/api/plugins/frog/lab/live", {"Origin": "http://testserver"}
    with _client(project) as client:
        monkeypatch.setattr(plugins, "host", PluginHost())
        with client.websocket_connect(path, headers=headers) as socket:
            client.post("/api/plugins/frog/lab/actions/note", json={"input": {"text": "x"}}, headers=headers)
            assert socket.receive_json() == {"type": "changed"}
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(path, headers={"Origin": "http://evil"}):
            pass
        client.portal.call(plugins.host.close)
    with (
        _client(project, has_host_access=False) as client,
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(path, headers=headers),
    ):
        pass


@pytest.fixture
def service(folder, monkeypatch):
    """The process of a running plugin service and its socket."""
    socket_folder = Path(tempfile.mkdtemp(prefix="gp-"))  # a socket path must stay below ~100 bytes
    socket = socket_folder / "service.sock"
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.plugin_service:app", "--app-dir", str(SRC), "--uds", str(socket),
         "--no-access-log", "--timeout-graceful-shutdown", "1"],
        env={**os.environ},
    )
    try:
        with httpx.Client(transport=httpx.HTTPTransport(uds=str(socket)), base_url="http://plugin-service") as probe:
            deadline = time.monotonic() + 30
            while not (socket.exists() and probe.get("/health").status_code == 200):
                assert process.poll() is None and time.monotonic() < deadline, "the plugin service did not start"
                time.sleep(0.1)
        yield process, str(socket)
    finally:
        process.terminate()
        process.wait(30)
        shutil.rmtree(socket_folder, ignore_errors=True)


def test_two_workers_share_one_server_and_its_events(service, folder, project):
    process, socket = service
    (folder / "server.py").write_text(SERVER + "\n@action\ndef pid(): return os.getpid()\n")

    async def main():
        first, second = RemotePluginHost(socket), RemotePluginHost(socket)
        events: asyncio.Queue[str] = asyncio.Queue()
        async with first.page(lab(), project, events.put) as gone:
            assert await first.call(lab(), project, "pid", {}) == await second.call(lab(), project, "pid", {})
            await second.call(lab(), project, "note", {"text": "x"})
            assert await asyncio.wait_for(events.get(), EVENT_TIMEOUT_SECONDS) == "changed"
            assert (await second.actions(lab(), project))[0]["name"] == "runs"
            with pytest.raises(PluginFailed, match="no such run"):
                await second.call(lab(), project, "broken", {})
            shutil.move(folder, folder.with_name("moved"))
            with pytest.raises(PluginNotFound):
                await second.call(plugins.Plugin("frog", "lab", folder, "", ""), project, "runs", {})
            process.terminate()
            await asyncio.wait_for(gone, EVENT_TIMEOUT_SECONDS)
        with pytest.raises(UpstreamUnavailable):
            await second.actions(plugins.get_plugin("frog", "moved"), project)
        await first.close()
        await second.close()

    asyncio.run(main())


def test_the_routes_use_the_service_and_close_the_page_when_it_ends(service, folder, project, monkeypatch):
    process, socket = service
    monkeypatch.setenv(plugin_service.SOCKET_VARIABLE, socket)
    monkeypatch.setattr("backend.websocket_origin.is_trusted_origin", lambda origin: origin == "http://testserver")
    path, headers = "/api/plugins/frog/lab", {"Origin": "http://testserver"}
    with _client(project) as client:
        with client.websocket_connect(f"{path}/live", headers=headers) as socket_:
            client.post(f"{path}/actions/note", json={"input": {"text": "x"}}, headers=headers)
            assert socket_.receive_json() == {"type": "changed"}
            process.terminate()
            with pytest.raises(WebSocketDisconnect) as closed:
                socket_.receive_json()
            assert closed.value.code == 1012
        process.wait(30)
        assert client.post(f"{path}/actions/runs", json={}, headers=headers).status_code == 503
        client.portal.call(plugin_service.aclose)


def test_the_projects_packages_win_over_the_backends_modules(folder, project):
    assert (HOST_PROGRAMS / "jupyter.py").is_file()
    (project / "jupyter.py").write_text("Repo = 'the project'")
    (folder / "server.py").write_text(
        "import sys, importlib.util\nfrom gigachad_plugin import action\n"
        "@action\ndef found():\n    import jupyter\n"
        "    return [jupyter.Repo, importlib.util.find_spec('plugin_runner') is None, sys.path]\n"
    )
    repo, is_runner_hidden, path = with_host(lambda host: host.call(lab(), project, "found", {}))
    assert (repo, is_runner_hidden) == ("the project", True)
    assert str(HOST_PROGRAMS) not in path
    runner = [sys.executable, str(HOST_PROGRAMS / "plugin_runner.py"), str(folder), "--project", str(project), "--call", "found"]
    checked = json.loads(subprocess.run(runner, capture_output=True, text=True, check=True).stdout)
    assert checked[:2] == ["the project", True] and str(HOST_PROGRAMS) not in checked[2]


def test_a_program_an_action_starts_cannot_read_the_calls(folder, project):
    program = "touch started; cat; until [ -e answered ]; do sleep 0.02; done"
    (folder / "server.py").write_text(
        "import subprocess\nfrom gigachad_plugin import action\n"
        f"@action\ndef swallow():\n    return subprocess.run(['sh', '-c', {program!r}], capture_output=True, text=True).stdout\n"
        "@action\ndef echo(value): return value\n"
    )

    async def use(host):
        swallowing = asyncio.create_task(host.call(lab(), project, "swallow", {}))
        await until((project / "started").exists)
        answers = [await host.call(lab(), project, "echo", {"value": value}) for value in range(3)]
        (project / "answered").touch()
        return await swallowing, answers

    assert with_host(use) == ("", [0, 1, 2])


def test_a_project_folder_that_appears_later_is_used(folder, project):
    async def use(host):
        before = await host.call(lab(), None, "cwd", {})
        after = await host.call(lab(), project, "cwd", {})
        unknown = await host.call(lab(), None, "cwd", {})
        return before, after, unknown

    assert with_host(use) == (str(folder), str(project), str(project))


def test_a_missing_project_folder_is_named(folder, project):
    with pytest.raises(PluginFailed, match="nowhere does not exist"):
        with_host(lambda host: host.actions(lab(), project / "nowhere"))


def test_absolute_patterns_are_watched_and_edits_still_reported(folder, project, tmp_path):
    outside = tmp_path / "data" / "runs"
    outside.mkdir(parents=True)
    server = SERVER + f"\n@action(watch='{outside}/*.json')\ndef outside(): return 1\n"
    (folder / "server.py").write_text(server)

    async def use(host):
        events: asyncio.Queue[str] = asyncio.Queue()
        async with host.page(lab(), project, events.put):
            (outside / "a.json").write_text("{}")
            assert await asyncio.wait_for(events.get(), EVENT_TIMEOUT_SECONDS) == "changed"
            (folder / "server.py").write_text(server + "\n")
            assert await asyncio.wait_for(events.get(), EVENT_TIMEOUT_SECONDS) == "reload"

    with_host(use)


def test_a_pattern_that_climbs_out_of_the_project_is_refused(folder, project):
    (folder / "server.py").write_text(SERVER.replace("runs/**/state.json", "../data/*.json"))
    with pytest.raises(PluginFailed, match="use an absolute pattern"):
        with_host(lambda host: host.actions(lab(), project))


@pytest.mark.parametrize(
    ("has_host_access", "others", "is_moved"),
    [(True, [], True), (False, [], False), (True, [("frog", {})], False)],
)
def test_a_rename_moves_the_plugins_only_for_their_owner(folder, monkeypatch, has_host_access, others, is_moved):
    store = MagicMock()
    store.update_project.return_value = {"name": "Toad", "slug": "toad", "archived": False}
    monkeypatch.setattr(project_routes, "get_postgres_pool", lambda: None)
    monkeypatch.setattr("lib.content.project_store.project_states", lambda _pool, _slugs, except_user: others)
    overrides = {get_project_store: store, get_request_identity: request_identity(has_host_access)}
    client = route_client(project_routes.router, overrides=overrides)
    assert client.patch("/api/projects/frog", json={"name": "Toad"}).status_code == 200
    assert bool(plugins.project_plugins("toad")) is is_moved
    assert bool(plugins.project_plugins("frog")) is not is_moved
