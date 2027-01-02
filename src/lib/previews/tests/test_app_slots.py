"""The warm app pool: claiming, switching and freeing running apps, and removing the unused ones."""

from collections.abc import Callable
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from typing import Any
import urllib.request

import pytest
import yaml

from lib.previews import app_slots, preview_runtime
from lib.previews.app_slots import apps, claim, maintain, refresh, release, remove, snapshot
from lib.previews.preview_runtime import PreviewError
from tests.support.git import git
from tests.support.processes import SERVE, file_server, free_ports, requires_proc, server_command

pytestmark = requires_proc

# Unlike the web process, which reads `page.txt` for each request, this one reads `api.txt` once at its start.
API = f"""{SERVE}
text = open("api.txt", "rb").read()
if text.startswith(b"broken"): sys.exit("api.txt is broken")
serve(sys.argv[1], lambda path: text)
"""


SECTION: dict[str, Any] = {
    "processes": [
        {
            "name": "web", "argv": file_server("{port.web}"), "ready_url": "http://127.0.0.1:{port.web}/page.txt",
            "keeps_running": True, "restart_on": [],
        },
        {
            "name": "api", "argv": server_command(API, "{port.api}"), "ready_url": "http://127.0.0.1:{port.api}/",
            "restart_on": ["api.txt"],
        },
    ],
    "url": "http://127.0.0.1:{port.web}/page.txt",
    "apps": {"main": {
        "description": "The app", "processes": ["web", "api"],
        "sync": [{"when": ["packages.lock"], "run": ["cp", "packages.lock", "installed.txt"]}],
        "version": {"file": "version.txt", "content": "{commit}", "url": "http://127.0.0.1:{port.web}/version.txt"},
    }},
}

find_user_manager = app_slots._manager_environment
ask_whether_machine_is_scarce = app_slots.is_machine_scarce


@pytest.fixture(autouse=True)
def slots(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(app_slots, "_manager_environment", dict)
    monkeypatch.setattr(app_slots, "_available_memory_mb", lambda: 10**6)
    monkeypatch.setattr(app_slots, "_cpu_wait_percent", lambda: 0.0)
    monkeypatch.setattr(app_slots, "is_machine_scarce", lambda: False)
    monkeypatch.setattr(app_slots, "SHORTAGE_WAIT_SECONDS", 0.0)
    monkeypatch.setattr(app_slots, "POLL_SECONDS", 0.02)
    monkeypatch.setattr(app_slots, "PORT_RESERVE", 0)
    monkeypatch.setattr(preview_runtime, "PREVIEW_PORTS", free_ports(8))
    yield
    for state in app_slots._states():
        remove(state.task_id)


@pytest.fixture
def set_machine(tmp_path, monkeypatch) -> Callable[..., None]:
    """Gives the machine a file with the passed entries."""
    machine_file = tmp_path / "machine.yaml"
    monkeypatch.setenv("GIGACHAD_MACHINE_FILE", str(machine_file))
    return lambda **entries: machine_file.write_text(yaml.safe_dump(entries))


@pytest.fixture
def worktrees(tmp_path) -> tuple[Path, Path]:
    """Two worktrees of one repository, each named by its `page.txt`."""
    repo = tmp_path / "repo"
    git(tmp_path, "init", "-q", "-b", "main", str(repo))
    files = {"factory.yaml": yaml.safe_dump({"preview": SECTION}), "page.txt": "base", "api.txt": "api", "packages.lock": "1"}
    for name, text in files.items():
        (repo / name).write_text(text)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "base")
    paths = tmp_path / "a", tmp_path / "b"
    for path in paths:
        git(repo, "worktree", "add", "-q", "-b", path.name, str(path))
        (path / "page.txt").write_text(path.name)
    return paths


def _page(url: str) -> str:
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.read().decode()


def _pids() -> dict[str, int]:
    (state,) = app_slots._states()
    return {process.name: process.pid for process in state.processes}


def test_a_second_claimant_gets_the_first_ones_warm_app_with_its_own_code(worktrees):
    a, b = worktrees
    first = claim("main", "agent-a", a)
    assert _page(first.url) == "a"
    web = _pids()["web"]
    assert release("agent-a") == [first.slot]
    second = claim("main", "agent-b", b)
    assert (second.slot, second.url, _page(second.url)) == (first.slot, first.url, "b")
    assert _pids()["web"] == web
    assert second.restarted == ["api"]


def test_a_refresh_restarts_only_what_changed_and_syncs_packages(worktrees):
    a, _ = worktrees
    claim("main", "agent-a", a)
    assert refresh("main", "agent-a", a).restarted == []
    (a / "page.txt").write_text("a2")
    answer = refresh("main", "agent-a", a)
    assert (answer.restarted, _page(answer.url)) == ([], "a2")
    (a / "api.txt").write_text("api2")
    (a / "packages.lock").write_text("2")
    assert refresh("main", "agent-a", a).restarted == ["api"]
    (state,) = app_slots._states()
    assert (app_slots._checkout(state) / "installed.txt").read_text() == "2"


def test_a_checkout_that_hangs_fails_the_call_and_the_next_one_succeeds(worktrees, monkeypatch):
    a, _ = worktrees
    monkeypatch.setattr(app_slots, "CHECKOUT_TIMEOUT_SECONDS", 1.0)
    (a / ".gitattributes").write_text("page.txt filter=hang")
    hang = "filter.hang.smudge"

    git(a, "config", hang, "sleep 3; cat")
    with pytest.raises(PreviewError):
        claim("main", "agent-a", a)
    git(a, "config", "--unset", hang)
    assert _page(claim("main", "agent-a", a).url) == "a"

    (a / "page.txt").write_text("a2")
    git(a, "config", hang, "sleep 3; cat")
    with pytest.raises(PreviewError):
        refresh("main", "agent-a", a)
    git(a, "config", "--unset", hang)
    assert _page(refresh("main", "agent-a", a).url) == "a2"


def test_a_snapshot_leaves_the_worktree_and_its_index_alone(worktrees):
    a, _ = worktrees
    (a / "new.txt").write_text("new")
    before = git(a, "status", "--porcelain")
    commit = snapshot(a)
    assert git(a, "status", "--porcelain") == before
    assert git(a, "show", f"{commit}:new.txt").strip() == "new"
    assert snapshot(a) == commit


def test_a_claim_serves_a_worktree_holding_a_nested_repository_without_a_commit(worktrees):
    a, _ = worktrees
    git(a, "init", "-q", "nested")
    (a / "nested" / "file.txt").write_text("nested")
    assert _page(claim("main", "agent-a", a).url) == "a"


def test_broken_code_is_reported_and_the_claim_survives_it(worktrees):
    a, _ = worktrees
    claim("main", "agent-a", a)
    (a / "api.txt").write_text("broken")
    with pytest.raises(PreviewError, match="is broken"):
        refresh("main", "agent-a", a)
    (a / "api.txt").write_text("fixed")
    assert refresh("main", "agent-a", a).restarted == ["api"]


def test_two_claimants_at_once_get_an_app_each(worktrees):
    answers = {}

    def claim_for(path: Path) -> None:
        answers[path.name] = claim("main", path.name, path)

    threads = [threading.Thread(target=claim_for, args=(path,)) for path in worktrees]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert {name: _page(answer.url) for name, answer in answers.items()} == {"a": "a", "b": "b"}
    assert answers["a"].slot != answers["b"].slot


@pytest.mark.parametrize(
    ("probe", "value", "reason"), [("_available_memory_mb", 19_000, "memory"), ("_cpu_wait_percent", 90.0, "CPU")],
)
def test_under_load_only_the_first_app_starts_and_a_freed_one_is_shared(
    worktrees, monkeypatch, set_machine, probe, value, reason,
):
    a, b = worktrees
    set_machine(appStartMb=15_000, appReserveMb=5_000)
    monkeypatch.setattr(app_slots, probe, lambda: value)
    first = claim("main", "agent-a", a)
    with pytest.raises(PreviewError, match=f"agent-a.*{reason}"):
        claim("main", "agent-b", b)
    release("agent-a")
    assert claim("main", "agent-b", b).slot == first.slot


def test_a_refused_machine_file_fails_the_claim_and_takes_no_slot(worktrees, set_machine):
    a, _ = worktrees
    set_machine(appStartMb=0)
    with pytest.raises(PreviewError, match=r"machine\.yaml: appStartMb: "):
        claim("main", "agent-a", a)
    assert app_slots._states() == []


def test_the_app_of_a_dead_claimant_is_free_and_an_unused_one_ends(worktrees):
    a, b = worktrees
    agent = subprocess.Popen(["sleep", "60"])
    first = claim("main", "agent-a", a, holder_pid=agent.pid)
    agent.kill()
    agent.wait()
    assert claim("main", "agent-b", b).slot == first.slot
    with pytest.raises(PreviewError, match="claim it first"):
        refresh("main", "agent-a", a)
    release("agent-b")
    assert maintain() == {}
    _age(1801)
    assert maintain() == {first.slot: "stopped"}
    assert _pids() == {}
    assert _page(claim("main", "agent-a", a).url) == "a"


def _age(seconds: float) -> None:
    (state,) = app_slots._states()
    _age_slot(state.task_id, seconds)


def _age_slot(slot: str, seconds: float) -> None:
    state = app_slots._read(slot)
    state.used_at -= seconds
    preview_runtime.write_state(state)


def _stopped_slot(holder: str, worktree: Path) -> str:
    """A slot *holder* released, its app ended for want of use."""
    slot = claim("main", holder, worktree).slot
    release(holder)
    _age_slot(slot, 1801)
    assert maintain() == {slot: "stopped"}
    return slot


def test_a_long_unused_stopped_slot_is_removed_and_its_ports_are_free_again(worktrees):
    a, _ = worktrees
    slot = _stopped_slot("agent-a", a)
    (state,) = app_slots._states()
    assert maintain() == {}
    _age(app_slots.REMOVE_SECONDS)
    assert maintain() == {slot: "removed"}
    assert not preview_runtime.preview_directory(slot).exists()
    assert slot not in git(a, "worktree", "list")
    assert preview_runtime.allocate_ports(list(state.ports)) == state.ports


def test_scarce_ports_remove_the_longest_unused_stopped_slot_first(worktrees, monkeypatch):
    a, b = worktrees
    claim("main", "agent-a", a)
    longest_unused = _stopped_slot("agent-b", b)
    release("agent-a")
    (other,) = {state.task_id for state in app_slots._states()} - {longest_unused}
    _age_slot(other, 1801)
    assert maintain() == {other: "stopped"}
    _age_slot(longest_unused, 100)
    monkeypatch.setattr(app_slots, "PORT_RESERVE", 5)  # of 8 ports each slot takes 2
    assert maintain() == {longest_unused: "removed"}
    assert maintain() == {}


@pytest.mark.parametrize("is_held", [True, False], ids=["held", "just released"])
def test_scarce_ports_leave_a_held_or_recently_used_slot_without_processes(worktrees, monkeypatch, is_held):
    a, _ = worktrees
    claim("main", "agent-a", a)
    if is_held:
        _age(1700)
    else:
        release("agent-a")
    (state,) = app_slots._states()
    app_slots._end(state, set(_pids()))
    monkeypatch.setattr(app_slots, "PORT_RESERVE", 8)
    assert maintain() == {}
    assert app_slots._states() == [state]


@pytest.mark.skipif(not find_user_manager(), reason="needs a systemd user manager")
def test_an_idle_app_is_frozen_compressed_when_memory_is_short_and_wakes_for_the_next_claimant(
    worktrees, monkeypatch, set_machine,
):
    monkeypatch.setattr(app_slots, "_manager_environment", find_user_manager)
    a, b = worktrees
    first = claim("main", "agent-a", a)
    release("agent-a")
    web = _pids()["web"]
    _age(301)
    assert maintain() == {first.slot: "frozen"}
    set_machine(appCompressBelowMb=20_000)
    monkeypatch.setattr(app_slots, "_available_memory_mb", lambda: 19_000)
    assert maintain() == {first.slot: "compressed"}
    assert maintain() == {}
    second = claim("main", "agent-b", b)
    assert (_page(second.url), _pids()["web"]) == ("b", web)


def test_a_scarce_machine_ends_apps_unused_for_5_minutes_but_never_one_in_use(worktrees, monkeypatch, set_machine):
    monkeypatch.setattr(app_slots, "is_machine_scarce", ask_whether_machine_is_scarce)
    a, _ = worktrees
    set_machine(appStopBelowMb=0, cores=10**6)
    first = claim("main", "agent-a", a)
    _age(301)
    set_machine(appStopBelowMb=10**9)  # more memory than any machine has
    assert maintain() == {}
    release("agent-a")
    assert maintain() == {}
    _age(301)
    assert maintain() == {first.slot: "stopped"}


def test_a_forgotten_claim_expires_unless_the_app_is_visited(worktrees):
    a, _ = worktrees
    first = claim("main", "agent-a", a)
    _age(1700)
    assert app_slots.visit("main", "agent-a", a) == first.url
    _age(1700)
    assert maintain() == {}
    _age(200)
    assert maintain() == {first.slot: "released"}
    with pytest.raises(PreviewError, match="claim it first"):
        app_slots.visit("main", "agent-a", a)


def _kill(name: str) -> None:
    pid = _pids()[name]
    os.killpg(pid, signal.SIGKILL)
    assert preview_runtime.wait_until_gone([pid], 5)


def test_a_crashed_process_is_started_again_by_a_refresh_and_a_claim(worktrees):
    a, b = worktrees
    first = claim("main", "agent-a", a)
    _kill("web")
    assert refresh("main", "agent-a", a).restarted == ["web"]
    _kill("web")
    release("agent-a")
    second = claim("main", "agent-b", b)
    assert (second.slot, second.restarted, _page(second.url)) == (first.slot, ["web", "api"], "b")


def _declare(worktree: Path, **app: Any) -> None:
    section = {**SECTION, "apps": {"main": {**SECTION["apps"]["main"], **app}}}
    (worktree / "factory.yaml").write_text(yaml.safe_dump({"preview": section}))


def test_a_failed_sync_is_repeated_and_the_claims_setup_made_up(worktrees, tmp_path):
    a, b = worktrees
    gate = tmp_path / "network"
    sync = ["sh", "-c", f"test -e {gate} && cp packages.lock installed.txt"]
    for worktree in worktrees:
        _declare(worktree, sync=[{"when": ["packages.lock"], "run": sync}], on_claim=[["mkdir", "{data_dir}/tools"]])
    gate.touch()
    claim("main", "agent-a", a)
    release("agent-a")
    gate.unlink()
    (b / "packages.lock").write_text("2")
    for attempt in (claim, refresh):
        with pytest.raises(PreviewError, match="exited with 1"):
            attempt("main", "agent-b", b)
    gate.touch()
    refresh("main", "agent-b", b)
    (state,) = app_slots._states()
    assert (app_slots._checkout(state) / "installed.txt").read_text() == "2"
    assert (Path(state.data_dir) / "tools").is_dir()
    api = _pids()["api"]
    assert refresh("main", "agent-b", b).restarted == []
    assert _pids()["api"] == api


def _declare_links(worktree: Path, links: str) -> None:
    """Let the app's `on_claim` leave *links* as its `links.json`."""
    (worktree / "sample_links.json").write_text(links)
    _declare(worktree, on_claim=[["cp", "sample_links.json", "{data_dir}/links.json"]])


def test_a_claim_and_a_refresh_answer_the_links_the_apps_setup_left(worktrees):
    a, _ = worktrees
    _declare_links(a, '[{"name": "Markdown document", "path": "?open=abc"}, {"name": "Thread", "path": "/m/thread"}]')
    first = claim("main", "agent-a", a)
    expected = [
        app_slots.AppLink(name="Markdown document", url=f"{first.url}?open=abc"),
        app_slots.AppLink(name="Thread", url=f"{first.url}/m/thread"),
    ]
    assert first.links == expected
    assert refresh("main", "agent-a", a).links == expected


def test_an_app_without_a_links_file_answers_no_links(worktrees):
    a, _ = worktrees
    assert claim("main", "agent-a", a).links == []


@pytest.mark.parametrize("links", ["not json", '[{"name": "Thread"}]'], ids=["no json", "no path"])
def test_a_malformed_links_file_is_refused_by_name(worktrees, links):
    a, _ = worktrees
    _declare_links(a, links)
    with pytest.raises(PreviewError, match=r"links\.json"):
        claim("main", "agent-a", a)


@pytest.fixture
def in_background(slots):
    """Runs a call in a thread: the thread and the errors it ended with. No call outlives the test."""
    threads = []

    def start(call) -> tuple[threading.Thread, list[str]]:
        errors: list[str] = []

        def run() -> None:
            try:
                call()
            except PreviewError as exc:
                errors.append(str(exc))

        threads.append(threading.Thread(target=run))
        threads[-1].start()
        return threads[-1], errors

    yield start
    for thread in threads:
        thread.join()


def test_a_slot_being_removed_is_not_claimed_and_keeps_no_other_claim_waiting(worktrees, monkeypatch, in_background):
    a, b = worktrees
    removed_slot = _stopped_slot("agent-a", a)
    (state,) = app_slots._states()
    _age(app_slots.REMOVE_SECONDS)
    is_removing, may_finish = threading.Event(), threading.Event()
    remove_tree = shutil.rmtree

    def remove_tree_slowly(path, *args, **kwargs):
        if Path(path) == app_slots._checkout(state):
            is_removing.set()
            may_finish.wait()
        remove_tree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", remove_tree_slowly)
    upkeep, upkeep_errors = in_background(maintain)
    try:
        assert is_removing.wait(10)
        claimed: list[app_slots.Claimed] = []
        claiming, _ = in_background(lambda: claimed.append(claim("main", "agent-b", b)))
        claiming.join(20)
        (answer,) = claimed
        assert (answer.slot != removed_slot, _page(answer.url)) == (True, "b")
    finally:
        may_finish.set()
    upkeep.join(10)
    assert upkeep_errors == []
    assert [state.task_id for state in app_slots._states()] == [answer.slot]


def test_a_release_ends_a_claim_that_waits_for_memory(worktrees, monkeypatch, in_background):
    a, b = worktrees
    claim("main", "agent-a", a)
    monkeypatch.setattr(app_slots, "_available_memory_mb", lambda: 9_000)
    monkeypatch.setattr(app_slots, "SHORTAGE_WAIT_SECONDS", 30.0)
    monkeypatch.setattr(app_slots, "SHORTAGE_POLL_SECONDS", 0.05)
    thread, errors = in_background(lambda: claim("main", "agent-b", b))
    assert release("agent-b") == []
    thread.join(10)
    assert errors == ["The claim was released"]
    release("agent-a")
    assert [state.holder for state in app_slots._states()] == [None]


def test_a_release_ends_a_claim_whose_app_is_starting(worktrees, in_background):
    a, _ = worktrees
    _declare(a, version={**SECTION["apps"]["main"]["version"], "content": "never"})
    thread, errors = in_background(lambda: claim("main", "agent-a", a))
    while not (states := app_slots._states()) or len(states[0].processes) < 2:
        time.sleep(0.02)
    assert release("agent-a") == [states[0].task_id]
    thread.join(10)
    assert errors == ["The claim was released"]


def test_a_released_claim_that_was_still_installing_is_freed_later(worktrees):
    a, _ = worktrees
    first = claim("main", "agent-a", a)
    app_slots._released_mark("agent-a").touch()  # what a release leaves that was cut off waiting for the slot
    assert maintain() == {first.slot: "released"}


def test_a_slot_whose_lock_file_an_older_release_holds_is_left_alone(worktrees, in_background):
    a, _ = worktrees
    slot = claim("main", "agent-a", a).slot
    release("agent-a")
    _age(1801)
    with (app_slots.state_root() / f"{slot}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert maintain() == {}
        removal, _ = in_background(lambda: remove(slot))
        removal.join(0.5)
        assert removal.is_alive()
        assert [state.task_id for state in app_slots._states()] == [slot]
    removal.join(10)
    assert app_slots._states() == []


def test_a_claim_is_not_given_away_while_its_refresh_runs(worktrees, tmp_path, in_background):
    a, b = worktrees
    started, gate = tmp_path / "started", tmp_path / "gate"
    first = claim("main", "agent-a", a)
    sync = ["sh", "-c", f"touch {started}; until test -e {gate}; do sleep 0.02; done"]
    _declare(a, sync=[{"when": ["packages.lock"], "run": sync}])
    (a / "packages.lock").write_text("2")
    _age(1790)
    thread, errors = in_background(lambda: refresh("main", "agent-a", a))
    while not started.exists():
        time.sleep(0.02)
    (state,) = app_slots._states()
    assert time.time() - state.used_at < 60
    try:
        assert claim("main", "agent-b", b).slot != first.slot
    finally:
        gate.touch()
    thread.join(20)
    assert errors == []


def test_a_slot_that_cannot_be_built_leaves_nothing_behind(worktrees):
    a, _ = worktrees
    section = {**SECTION, "setup": [["false"]]}
    (a / "factory.yaml").write_text(yaml.safe_dump({"preview": section}))
    with pytest.raises(PreviewError):
        claim("main", "agent-a", a)
    assert app_slots._states() == []


def test_an_unknown_app_names_the_defined_ones(worktrees):
    assert apps(worktrees[0]) == {"main": "The app"}
    with pytest.raises(PreviewError, match="defined are: main"):
        claim("other", "agent-a", worktrees[0])
