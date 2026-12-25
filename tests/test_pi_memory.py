"""`/api/pi/memory/*`: the Memory window's host-only relay to genai-host's user memory routes (genai-host stubbed)."""

import json

from fastapi.testclient import TestClient
import httpx
import pytest

from backend.identity import get_request_identity
from backend.routes.pi import router
from lib import genai_host
from tests.support.routes import request_identity, route_client

TREE = [
    {
        "path": "coding",
        "descriptor": "How the user codes",
        "factCount": 0,
        "children": [{"path": "coding/python", "descriptor": "Python habits", "factCount": 1, "children": []}],
    }
]
TOPIC = {
    "path": "coding/python",
    "descriptor": "Python habits",
    "facts": [{"id": "f1", "text": "Prefers uv", "at": "2025-01-01T00:00:00.000Z", "by": "user", "why": "user said so"}],
}
EDIT_RESULTS = {"results": [{"ok": True, "id": "f2"}, {"ok": True}, {"ok": False, "code": "conflict", "message": "changed meanwhile"}]}


@pytest.fixture(autouse=True)
def token_file(tmp_path, monkeypatch):
    path = tmp_path / "genai-host.token"
    path.write_text("secret-token\n")
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(path))


class FakeHost:
    """Answers `METHOD /path` from `routes` and keeps every request."""

    def __init__(self, routes: dict[str, tuple[int, object]]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status, body = self.routes[f"{request.method} {request.url.path}"]
        return httpx.Response(status, json=body)


def _serve(monkeypatch, routes: dict[str, tuple[int, object]]) -> FakeHost:
    host = FakeHost(routes)
    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(host.handle))
    return host


def _client(has_host_access: bool = True) -> TestClient:
    return route_client(router, overrides={get_request_identity: request_identity(has_host_access)})


def test_a_login_without_host_access_is_refused(monkeypatch):
    host = _serve(monkeypatch, {"GET /memory/tree": (200, TREE)})

    response = _client(has_host_access=False).get("/api/pi/memory/tree")

    assert response.status_code == 403
    assert host.requests == []


def test_genai_hosts_answers_pass_through_unchanged(monkeypatch):
    routes = {"GET /memory/tree": (200, TREE), "GET /memory/topic": (200, TOPIC), "POST /memory/edit": (200, EDIT_RESULTS)}
    host = _serve(monkeypatch, routes)
    edits = [
        {"op": "add", "topic": "coding/python", "text": "Likes ruff", "why": "user said so"},
        {"op": "remove", "topic": "coding/python", "id": "f1", "why": "outdated"},
        {"op": "update", "topic": "coding/python", "id": "f1", "text": "x", "why": "w", "expect": "old"},
    ]
    client = _client()

    tree = client.get("/api/pi/memory/tree")
    subtree = client.get("/api/pi/memory/tree", params={"path": "coding"})
    topic = client.get("/api/pi/memory/topic", params={"path": "coding/python"})
    edited = client.post("/api/pi/memory/edit", json={"edits": edits})

    assert [tree.json(), subtree.json(), topic.json(), edited.json()] == [TREE, TREE, TOPIC, EDIT_RESULTS]
    assert [request.url.params.get("path") for request in host.requests[:3]] == [None, "coding", "coding/python"]
    assert json.loads(host.requests[3].content) == {"edits": edits}


@pytest.mark.parametrize(
    ("method", "path", "status", "body"),
    [
        ("GET", "/memory/topic", 404, {"code": "not_found", "message": "no topic missing; list the topics with the tree"}),
        ("GET", "/memory/tree", 400, {"code": "invalid", "message": "bad path"}),
        ("POST", "/memory/edit", 409, {"code": "busy", "message": "locked; try again shortly"}),
        ("GET", "/memory/topic", 500, {"code": "corrupt", "message": "broken log"}),
    ],
)
def test_genai_hosts_error_status_and_body_pass_through(monkeypatch, method, path, status, body):
    _serve(monkeypatch, {f"{method} {path}": (status, body)})

    response = _client().request(method, f"/api/pi{path}", json={"edits": []} if method == "POST" else None)

    assert (response.status_code, response.json()) == (status, body)


def test_findings_are_read_from_the_repository_a_worktree_belongs_to(monkeypatch, tmp_path):
    host = _serve(
        monkeypatch,
        {
            "GET /explorations": (200, {"explorations": ["shop/explorations/locking"]}),
            "GET /explorations/overview": (200, {"markdown": "# Findings"}),
        },
    )
    monkeypatch.setattr("backend.routes.pi.git.main_checkout", lambda _folder: tmp_path / "shop")

    listed = _client().get("/api/pi/findings", params={"repo": "/worktrees/shop/slot-1"})
    overview = _client().get(
        "/api/pi/findings/overview", params={"path": "shop/explorations/locking", "session": ["harness-1", "thread-1"]}
    )

    assert listed.json() == {"explorations": ["shop/explorations/locking"]}
    assert overview.json() == {"markdown": "# Findings"}
    assert [request.url.params.multi_items() for request in host.requests] == [
        [("repository", "shop")],
        [("path", "shop/explorations/locking"), ("session", "harness-1"), ("session", "thread-1")],
    ]
