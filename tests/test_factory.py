"""The factory routes pass core actions through a fake factory core and stop a preview before `tasks.remove`.

- The core stands in for `lib.factory_client.factory_cli`'s `factory_call`/`factory_actions`; it keeps tasks like the core,
  and refuses as `lib.factory_client.factory_cli` does (`FactoryCallError`, `FactoryPluginMissing`). The CLI run itself:
  `src/lib/factory_client/tests/test_factory_cli.py`
"""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from backend.http_plumbing import TransferMiddleware
from backend.identity import get_request_identity
from backend.routes.deps import get_thread_owners
from backend.routes.factory import router
from lib.factory_client import factory_cli
from lib.previews import preview_runtime
from lib.threads import engine
from tests.support.routes import request_identity, route_client

TASK_ID = "6f1c2a3b-4d5e-4f60-8a7b-9c0d1e2f3a4b"
ACTIONS = {"tasks.get": {"summary": "One task", "params": {"type": "object", "required": ["id"], "properties": {}}, "mutates": False}}
STATUS = {
    "invalid": 400,
    "not_found": 404,
    "busy": 409,
    "refused": 409,
    "failed": 500,
    "factory_plugin_missing": 503,
}


def _view(task_id: str = TASK_ID, state: str | None = "done", running: bool = False) -> dict[str, Any]:
    """The part of a `tasks.get` answer the routes read; the core names no worktree in it."""
    return {
        "id": task_id, "repo": "/repo", "branch": "task", "state": state, "running": running,
        "merged": None, "wave": None, "settings": {"branch": "main", "maxRounds": 3},
    }


@dataclass
class FakeCore:
    """The factory core over a few tasks. `calls` keeps `(action, params)` of every call, `origins` its origin."""

    tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    origins: list[str | None] = field(default_factory=list)
    # action -> (code, message) or (code, message, detail) the core answers it with.
    refusals: dict[str, tuple[str, str] | tuple[str, str, dict[str, Any]]] = field(default_factory=dict)

    # The `base` of a `tasks.diff` answer, None: an older core that does not name it.
    diff_base: str | None = None

    async def factory_call(self, action: str, params: dict[str, Any], origin: str | None = None) -> Any:
        self.calls.append((action, json.loads(json.dumps(params))))
        self.origins.append(origin)
        if refusal := self.refusals.get(action):
            code, message, *detail = refusal
            if code == "factory_plugin_missing":
                raise factory_cli.FactoryPluginMissing(message)
            raise factory_cli.FactoryCallError(code, message, detail[0] if detail else None)
        return self._call(action, params)

    async def factory_actions(self) -> dict[str, Any]:
        return ACTIONS

    def _call(self, action: str, params: dict[str, Any]) -> Any:
        match action:
            case "tasks.get":
                return self._task(params["id"])
            case "tasks.remove":
                task = self._task(params["id"])
                del self.tasks[task["id"]]
                return {"removed": task["id"], "dropped": None}
            case "tasks.diff":
                return {"diff": "", "files": []} | ({"base": self.diff_base} if self.diff_base else {})
        return {"action": action, "params": params}

    def _task(self, prefix: str) -> dict[str, Any]:
        task = next((task for task_id, task in self.tasks.items() if task_id.startswith(prefix)), None)
        if task is None:
            raise factory_cli.FactoryCallError("not_found", f'no task has an id starting with "{prefix}"')
        return task


@pytest.fixture
def host(monkeypatch) -> FakeCore:
    fake = FakeCore()
    monkeypatch.setattr(factory_cli, "factory_call", fake.factory_call)
    monkeypatch.setattr(factory_cli, "factory_actions", fake.factory_actions)
    return fake


@pytest.fixture
def stopped_previews(monkeypatch) -> list[str]:
    """The ids of the tasks whose preview was stopped, in place of `lib.previews.preview_runtime`'s processes."""
    stopped: list[str] = []
    monkeypatch.setattr(preview_runtime, "stop_preview", stopped.append)
    return stopped


@pytest.fixture
def client(host, stopped_previews) -> TestClient:
    return route_client(router, overrides={get_request_identity: request_identity()})


def test_a_call_runs_the_core_action_and_answers_its_result_as_it_is(client, host):
    params = {"repo": "/repo", "title": "Rename", "request": "Call it Library", "overrides": {"maxRounds": 1}, "tag": "plugin/m1/w1"}

    response = client.post("/api/factory/call", json={"action": "tasks.start", "params": params})

    assert response.status_code == 200, response.text
    assert response.json() == {"action": "tasks.start", "params": params}
    assert host.calls == [("tasks.start", params)]


def test_a_start_without_a_tag_is_tagged_with_the_requesting_login(client, host):
    params = {"repo": "/repo", "title": "Rename", "request": "Call it Library"}

    response = client.post("/api/factory/call", json={"action": "tasks.start", "params": params})

    assert response.status_code == 200, response.text
    assert host.calls == [("tasks.start", params | {"tag": "me@example.test"})]


def test_a_login_that_is_no_valid_tag_is_tagged_with_its_refused_characters_replaced(host, stopped_previews):
    identity = request_identity()
    client = route_client(router, overrides={get_request_identity: replace(identity, login="o'neil!/x y@example.test")})
    params = {"repo": "/repo", "title": "Rename", "request": "Call it Library"}

    response = client.post("/api/factory/call", json={"action": "tasks.start", "params": params})

    assert response.status_code == 200, response.text
    assert host.calls == [("tasks.start", params | {"tag": "o-neil--x-y@example.test"})]


def test_a_call_without_params_sends_an_empty_object(client, host):
    assert client.post("/api/factory/call", json={"action": "repos.list"}).status_code == 200
    assert host.calls == [("repos.list", {})]


def test_an_unchanged_list_is_answered_without_its_body(host, stopped_previews):
    client = route_client(router, overrides={get_request_identity: request_identity()})
    client = TestClient(TransferMiddleware(client.app))
    query = {"action": "waves.list", "params": '{"repo": "/repo"}'}

    first = client.get("/api/factory/read", params=query)
    again = client.get("/api/factory/read", params=query, headers={"If-None-Match": first.headers["etag"]})

    assert first.json() == {"action": "waves.list", "params": {"repo": "/repo"}}
    assert (again.status_code, again.content) == (304, b"")


def test_only_lists_are_read_by_url(client, host):
    assert client.get("/api/factory/read", params={"action": "tasks.remove", "params": '{"id": "6f1c"}'}).status_code == 400
    assert client.get("/api/factory/read", params={"action": "waves.list", "params": "["}).status_code == 422
    assert host.calls == []


def test_the_calling_session_goes_to_the_core_beside_the_params(client, host):
    with_origin = {"action": "brainstorm.open", "params": {"repo": "/repo"}, "origin": "s1"}
    assert client.post("/api/factory/call", json=with_origin).status_code == 200
    assert client.post("/api/factory/call", json={"action": "repos.list", "params": {}}).status_code == 200

    assert host.calls == [("brainstorm.open", {"repo": "/repo"}), ("repos.list", {})]
    assert host.origins == ["s1", None]


@pytest.mark.parametrize("code", list(STATUS))
def test_a_core_refusal_answers_its_status_with_code_and_message(client, host, code):
    host.refusals["tasks.retry"] = (code, "task 6f1c2a3b is done, retry needs blocked or cancelled")

    response = client.post("/api/factory/call", json={"action": "tasks.retry", "params": {"id": "6f1c"}})

    assert response.status_code == STATUS[code]
    assert response.json() == {"detail": {"code": code, "message": "task 6f1c2a3b is done, retry needs blocked or cancelled"}}


def test_actions_are_the_cores(client):
    response = client.get("/api/factory/actions")

    assert (response.status_code, response.json()) == (200, {"actions": ACTIONS})


def test_the_routes_need_host_access(host):
    outsider = route_client(router, overrides={get_request_identity: request_identity(has_host_access=False)})

    assert outsider.post("/api/factory/call", json={"action": "repos.list", "params": {}}).status_code == 403
    assert outsider.get("/api/factory/actions").status_code == 403
    assert host.calls == []


def test_remove_stops_the_removed_tasks_preview_by_its_full_id(client, host, stopped_previews):
    host.tasks[TASK_ID] = _view()

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": "6f1c", "force": True}})

    assert response.status_code == 200, response.text
    assert response.json() == {"removed": TASK_ID, "dropped": None}
    assert stopped_previews == [TASK_ID]
    assert host.calls[-1] == ("tasks.remove", {"id": "6f1c", "force": True})


def _git(repo: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _repo_with_merged_task(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "a.txt").write_text("base\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    (repo / "feature.txt").write_text("feature\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "task")
    return repo, _git(repo, "rev-parse", "HEAD")


def _merged_host(host: FakeCore, repo: Path, commit: str) -> None:
    host.tasks[TASK_ID] = _view() | {"repo": str(repo), "merged": commit}


def test_removing_a_merged_task_reverts_its_commit(client, host, stopped_previews, tmp_path):
    repo, commit = _repo_with_merged_task(tmp_path)
    _merged_host(host, repo, commit)

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": TASK_ID}})

    assert response.status_code == 200, response.text
    assert not (repo / "feature.txt").exists()
    assert (repo / "a.txt").exists()


@pytest.mark.parametrize("force", [False, True])
def test_a_waves_merged_task_is_kept_with_its_code(client, host, stopped_previews, tmp_path, force):
    repo, commit = _repo_with_merged_task(tmp_path)
    _merged_host(host, repo, commit)
    host.tasks[TASK_ID]["wave"] = "3f2a91c0"
    state_before = _repository_state(repo)
    params = {"id": TASK_ID, "force": force}

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": params})

    assert (response.status_code, response.json()["detail"]["code"]) == (409, "refused")
    assert "belongs to a wave" in response.json()["detail"]["message"]
    assert [action for action, _ in host.calls] == ["tasks.get"]
    assert stopped_previews == []
    assert _repository_state(repo) == state_before


def test_a_failed_revert_keeps_the_task(client, host, stopped_previews, tmp_path):
    repo, commit = _repo_with_merged_task(tmp_path)
    (repo / "feature.txt").write_text("changed later\n")
    _git(repo, "commit", "-qam", "later")
    _merged_host(host, repo, commit)

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": TASK_ID}})

    assert response.status_code == 409
    assert TASK_ID in host.tasks
    assert (repo / "feature.txt").read_text() == "changed later\n"
    assert _git(repo, "status", "--porcelain") == ""


def _check_out_foreign_branch(repo: Path) -> None:
    _git(repo, "checkout", "-q", "-b", "foreign")


def _change_reverted_file(repo: Path) -> None:
    (repo / "feature.txt").write_text("the owner's work\n")


def _stage_unrelated_change(repo: Path) -> None:
    (repo / "a.txt").write_text("the owner's work\n")
    _git(repo, "add", "a.txt")


def _put_ignored_file_in_the_way(repo: Path) -> None:
    """The task deleted a file; the owner has an ignored one at its path, which the revert would write over."""
    _git(repo, "rm", "-q", "a.txt")
    _git(repo, "commit", "-q", "--amend", "-m", "task")
    (repo / ".git" / "info" / "exclude").write_text("a.txt\n")
    (repo / "a.txt").write_text("the owner's work\n")


def _commit_other_file(repo: Path) -> None:
    (repo / "other.txt").write_text("other\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "other")


def _open_revert(repo: Path) -> None:
    _commit_other_file(repo)
    _git(repo, "revert", "--no-commit", "HEAD")


def _open_revert_without_changes(repo: Path) -> None:
    """The owner resolved a revert to no change: nothing staged tells of it, only its state in the git directory."""
    _open_revert(repo)
    _git(repo, "checkout", "-q", "HEAD", "--", "other.txt")


def _open_merge(repo: Path) -> None:
    _git(repo, "checkout", "-q", "-b", "side")
    _commit_other_file(repo)
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "--no-commit", "side")


def _open_rebase(repo: Path) -> None:
    _commit_other_file(repo)
    _git(repo, "-c", "sequence.editor=sed -i 1ibreak", "rebase", "-q", "-i", "HEAD^")


def _repository_state(repo: Path) -> dict[str, bytes]:
    """HEAD, branch tips, staged content, what an open operation keeps, and every file of the checkout."""
    git_dir = repo / ".git"
    operation_files = [path for pattern in ("*_HEAD", "sequencer/*", "rebase-merge/*") for path in git_dir.glob(pattern)]
    checkout_files = [path for path in repo.rglob("*") if git_dir not in path.parents]
    files = [git_dir / "HEAD", *operation_files, *checkout_files]
    refs_and_index = _git(repo, "show-ref") + _git(repo, "ls-files", "--stage")
    return {str(path): path.read_bytes() for path in files if path.is_file()} | {"refs and index": refs_and_index.encode()}


@pytest.mark.parametrize(("occupy_checkout", "reason"), [
    (_check_out_foreign_branch, "main is not checked out"),
    (_change_reverted_file, "uncommitted changes"),
    (_put_ignored_file_in_the_way, "overwrite the ignored file a.txt"),
    (_stage_unrelated_change, "staged changes"),
    (_open_revert, "a revert is in progress"),
    (_open_revert_without_changes, "a revert is in progress"),
    (_open_merge, "a merge is in progress"),
    (_open_rebase, "a rebase is in progress"),
])
def test_a_checkout_the_revert_cannot_use_keeps_the_task_and_stays_untouched(
    client, host, stopped_previews, tmp_path, occupy_checkout, reason,
):
    repo, _ = _repo_with_merged_task(tmp_path)
    occupy_checkout(repo)
    _merged_host(host, repo, _git(repo, "log", "--all", "--grep=^task$", "--format=%H", "-1"))
    state_before = _repository_state(repo)

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": TASK_ID}})

    assert (response.status_code, response.json()["detail"]["code"]) == (409, "refused")
    assert reason in response.json()["detail"]["message"]
    assert [action for action, _ in host.calls] == ["tasks.get"]
    assert stopped_previews == []
    assert _repository_state(repo) == state_before


def test_uncommitted_changes_beside_the_revert_survive_it(client, host, stopped_previews, tmp_path):
    repo, commit = _repo_with_merged_task(tmp_path)
    (repo / "a.txt").write_text("the owner's work\n")
    _merged_host(host, repo, commit)

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": TASK_ID}})

    assert response.status_code == 200, response.text
    assert not (repo / "feature.txt").exists()
    assert (repo / "a.txt").read_text() == "the owner's work\n"


def test_a_revert_opened_while_the_task_is_removed_is_not_aborted(client, host, stopped_previews, tmp_path, monkeypatch):
    repo, commit = _repo_with_merged_task(tmp_path)
    _merged_host(host, repo, commit)
    # The preview stops between the removal and the revert.
    monkeypatch.setattr(preview_runtime, "stop_preview", lambda _task_id: _open_revert(repo))

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": TASK_ID}})

    assert (response.status_code, response.json()["detail"]["code"]) == (409, "failed")
    assert (repo / ".git" / "REVERT_HEAD").exists()


def test_a_task_whose_change_is_gone_already_is_removed_without_a_revert(client, host, stopped_previews, tmp_path):
    repo, commit = _repo_with_merged_task(tmp_path)
    _git(repo, "rm", "-q", "feature.txt")
    _git(repo, "commit", "-qm", "drop the feature by hand")
    _merged_host(host, repo, commit)
    head = _git(repo, "rev-parse", "HEAD")

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": TASK_ID}})

    assert response.status_code == 200, response.text
    assert _git(repo, "rev-parse", "HEAD") == head


def test_a_task_that_merged_nothing_is_removed_without_a_revert(client, host, stopped_previews, tmp_path):
    repo, _commit = _repo_with_merged_task(tmp_path)
    host.tasks[TASK_ID] = _view() | {"repo": str(repo), "merged": None, "reason": "no_changes"}

    assert client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": TASK_ID}}).status_code == 200
    assert (repo / "feature.txt").exists()


def test_a_task_whose_commit_is_not_on_the_checkout_is_kept(client, host, stopped_previews, tmp_path):
    """The target's history was rewritten: the task's change is on it, its commit is not."""
    repo, commit = _repo_with_merged_task(tmp_path)
    _git(repo, "reset", "-q", "--hard", "HEAD^")
    _git(repo, "branch", "-M", "main")
    (repo / "feature.txt").write_text("feature\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "rewritten")
    _merged_host(host, repo, commit)

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": TASK_ID}})

    assert (response.status_code, response.json()["detail"]["code"]) == (409, "refused")
    assert TASK_ID in host.tasks
    assert (repo / "feature.txt").exists()


def test_a_refused_remove_keeps_the_preview_and_passes_the_cores_detail(client, host, stopped_previews):
    host.tasks[TASK_ID] = _view()
    refusal = "task 6f1c2a3b has 2 unmerged commits, remove it with force"
    host.refusals["tasks.remove"] = ("refused", refusal, {"force": True})

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": TASK_ID}})

    assert response.status_code == 409
    assert response.json() == {"detail": {"code": "refused", "message": refusal, "detail": {"force": True}}}
    assert stopped_previews == []


def test_remove_of_an_unknown_task_is_the_cores_404(client, host, stopped_previews):
    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": "abcd"}})

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "not_found"
    assert stopped_previews == []


def test_a_preview_that_does_not_stop_after_the_removal_is_502(client, host, monkeypatch):
    host.tasks[TASK_ID] = _view()

    def stop_preview(_task_id: str) -> None:
        raise preview_runtime.PreviewError("The preview database could not be dropped")

    monkeypatch.setattr(preview_runtime, "stop_preview", stop_preview)

    response = client.post("/api/factory/call", json={"action": "tasks.remove", "params": {"id": TASK_ID}})

    assert response.status_code == 502
    assert response.json() == {
        "detail": {
            "code": "failed",
            "message": f"Task {TASK_ID} was removed, its preview did not stop: The preview database could not be dropped",
        }
    }
    assert TASK_ID not in host.tasks


@pytest.mark.parametrize("names_base", [True, False], ids=["core names the base", "older core without the field"])
def test_the_task_diff_route_diffs_committed_and_uncommitted_changes(client, host, tmp_path, names_base):
    repo, stack = _repo_with_merged_task(tmp_path)
    _git(repo, "branch", "task")
    _git(repo, "reset", "-q", "--hard", "HEAD^")
    _git(repo, "branch", "-M", "main")
    worktree = tmp_path / "worktree"
    _git(repo, "worktree", "add", "-q", str(worktree), "task")
    (worktree / "uncommitted.txt").write_text("new\n")
    host.tasks[TASK_ID] = _view(state="running", running=True) | {"repo": str(repo)}
    host.diff_base = stack if names_base else None

    response = client.get(f"/api/factory/tasks/{TASK_ID}/diff")

    assert response.status_code == 200, response.text
    body = response.json()
    branch_files = [] if names_base else [{"path": "feature.txt", "added": 1, "removed": 0}]
    assert body["files"] == [*branch_files, {"path": "uncommitted.txt", "added": 1, "removed": 0}]
    assert body["base"] == (stack if names_base else _git(repo, "rev-parse", "main"))
    assert "b/uncommitted.txt" in body["diff"]
    assert host.calls == [("tasks.get", {"id": TASK_ID}), ("tasks.diff", {"id": TASK_ID})]


def test_the_task_diff_since_the_session_start_asks_the_core_for_that_base(client, host, tmp_path):
    host.tasks[TASK_ID] = _view(state="running", running=True) | {"repo": str(_repo_with_merged_task(tmp_path)[0])}
    _git(Path(host.tasks[TASK_ID]["repo"]), "branch", "task")
    _git(Path(host.tasks[TASK_ID]["repo"]), "branch", "-M", "main")
    host.diff_base = _git(Path(host.tasks[TASK_ID]["repo"]), "rev-parse", "HEAD^")

    response = client.get(f"/api/factory/tasks/{TASK_ID}/diff", params={"since": "session"})

    assert response.status_code == 200, response.text
    assert response.json()["base"] == host.diff_base
    assert host.calls[-1] == ("tasks.diff", {"id": TASK_ID, "since": "start"})


def test_the_diff_of_a_task_that_has_not_started_is_refused(client, host, tmp_path):
    repo, _ = _repo_with_merged_task(tmp_path)
    host.tasks[TASK_ID] = _view(state=None) | {"repo": str(repo), "settings": None}

    assert client.get(f"/api/factory/tasks/{TASK_ID}/diff").status_code == 409


@pytest.mark.parametrize(
    ("answered", "status"),
    [({"settings": {"maxRounds": 3}}, 502), ({"state": None, "settings": None}, 409)],
    ids=["unknown shape", "not started"],
)
def test_the_diff_route_tells_an_unknown_task_answer_from_a_task_without_settings(client, host, answered, status):
    host.tasks[TASK_ID] = _view() | answered

    assert client.get(f"/api/factory/tasks/{TASK_ID}/diff").status_code == status


class FakeThreads:
    """The engine's and the owners' part in a question; `fails_reading`: the engine cannot open a thread read-only."""

    def __init__(self, fails_reading: bool = False) -> None:
        self.fails_reading = fails_reading
        self.steps: list[tuple[Any, ...]] = []

    def _summary(self, is_read_only: bool) -> engine.ThreadSummary:
        return engine.ThreadSummary(
            thread_id="question", title=None, cwd="/repo", harness="pi",
            model=engine.ModelRef(harness="pi", model="anthropic/sonnet"),
            created_at="2026-12-26T01:00:00Z", updated_at="2026-12-26T01:00:00Z",
            status="idle", archived=False, pinned=False, parent_thread_id=None, is_read_only=is_read_only,
        )

    async def create_thread(self, folder: Path, _deviations: engine.Deviations) -> engine.ThreadSummary:
        self.steps.append(("create", folder))
        return self._summary(is_read_only=False)

    async def move_thread(self, thread_id: str, folder: Path, *, read_only: bool = False) -> engine.ThreadSummary:
        self.steps.append(("move", thread_id, folder, read_only))
        if self.fails_reading:
            raise RuntimeError("cannot open a session read-only")
        return self._summary(is_read_only=True)

    async def delete_thread(self, thread_id: str) -> None:
        self.steps.append(("delete", thread_id))

    def register_side_question(self, thread_id: str, _parent: str) -> None:
        self.steps.append(("hide", thread_id))


def _question_client(monkeypatch, threads: FakeThreads) -> TestClient:
    for name in ("create_thread", "move_thread", "delete_thread"):
        monkeypatch.setattr(engine, name, getattr(threads, name))
    return route_client(router, overrides={get_request_identity: request_identity(), get_thread_owners: threads})


def test_a_question_gets_a_hidden_thread_that_only_reads_the_tasks_folder(host, tmp_path, monkeypatch):
    repo, _ = _repo_with_merged_task(tmp_path)
    worktree = tmp_path / "worktree"
    _git(repo, "worktree", "add", "-q", "-b", "task", str(worktree))
    host.tasks[TASK_ID] = _view() | {"repo": str(repo)}
    threads = FakeThreads()

    response = _question_client(monkeypatch, threads).post(f"/api/factory/tasks/{TASK_ID}/questions")

    assert response.status_code == 200, response.text
    assert response.json()["isReadOnly"] is True
    assert threads.steps == [("create", worktree), ("move", "question", worktree, True), ("hide", "question")]


def test_a_question_that_cannot_be_read_only_leaves_no_thread(host, monkeypatch):
    host.tasks[TASK_ID] = _view() | {"merged": "abc123"}
    threads = FakeThreads(fails_reading=True)

    with pytest.raises(RuntimeError):
        _question_client(monkeypatch, threads).post(f"/api/factory/tasks/{TASK_ID}/questions")

    assert threads.steps == [
        ("create", Path("/repo")), ("move", "question", Path("/repo"), True), ("delete", "question"),
    ]


def test_a_question_about_a_task_without_its_folder_is_refused(host, tmp_path, monkeypatch):
    repo, _ = _repo_with_merged_task(tmp_path)
    host.tasks[TASK_ID] = _view() | {"repo": str(repo)}
    threads = FakeThreads()

    assert _question_client(monkeypatch, threads).post(f"/api/factory/tasks/{TASK_ID}/questions").status_code == 409
    assert threads.steps == []
