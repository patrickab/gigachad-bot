import json

from fastapi.testclient import TestClient
import pytest

from backend.identity import get_request_identity
from backend.routes.pi import router
from tests.support.genai_host import genai_host_token_fixture, serve_genai_host  # noqa: F401
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("genai_host_token")

TREE = [
    {
        "path": "coding",
        "descriptor": "How the user codes",
        "factCount": 0,
        "pinned": True,
        "children": [{"path": "coding/python", "descriptor": "Python habits", "factCount": 1, "pinned": False, "children": []}],
    }
]
TOPIC = {
    "path": "coding/python",
    "descriptor": "Python habits",
    "pinned": True,
    "facts": [{"id": "f1", "text": "Prefers uv", "at": "2025-01-01T00:00:00.000Z", "by": "user", "why": "user said so"}],
}
EDIT_RESULTS = {"results": [{"ok": True, "id": "f2"}, {"ok": True}, {"ok": False, "code": "conflict", "message": "changed meanwhile"}]}


def _client() -> TestClient:
    return route_client(router, overrides={get_request_identity: request_identity()})


def test_genai_hosts_answers_pass_through_unchanged(monkeypatch):
    routes = {"GET /memory/tree": (200, TREE), "GET /memory/topic": (200, TOPIC), "POST /memory/edit": (200, EDIT_RESULTS)}
    host = serve_genai_host(monkeypatch, routes)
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
    serve_genai_host(monkeypatch, {f"{method} {path}": (status, body)})

    response = _client().request(method, f"/api/pi{path}", json={"edits": []} if method == "POST" else None)

    assert (response.status_code, response.json()) == (status, body)


NOTE_ENTRY = {
    "name": "raft",
    "folder": "sync",
    "title": "Raft",
    "summary": "Consensus by a leader",
    "tags": ["consensus"],
    "links": ["crdt"],
    "created": "2026-01-01",
    "isUnread": True,
    "updatedAt": "2026-01-01T00:00:00.000Z",
    "length": 4,
}
NOTE = {**NOTE_ENTRY, "body": "Text", "source": "---\ntitle: Raft\n---\n\nText\n"}


@pytest.mark.parametrize(
    ("path", "params", "answer"),
    [
        ("/zettelkasten/notes", {"query": "#consensus leader"}, [NOTE_ENTRY]),
        ("/zettelkasten/note", {"name": "What is Raft (intro)"}, NOTE),
        ("/zettelkasten/folders", {}, ["R&D", "sync"]),
    ],
)
def test_zettelkasten_reads_pass_through_unchanged(monkeypatch, path, params, answer):
    host = serve_genai_host(monkeypatch, {f"GET {path}": (200, answer)})

    response = _client().get(f"/api/pi{path}", params=params)

    assert (response.status_code, response.json()) == (200, answer)
    assert dict(host.requests[0].url.params) == params


ZETTELKASTEN_CHANGES = [
    ("/zettelkasten/read", {"name": "raft"}),
    ("/zettelkasten/delete", {"name": "raft"}),
    ("/zettelkasten/edit", {"name": "raft", "source": "new", "replaced": "old"}),
    ("/zettelkasten/move", {"name": "raft", "folder": ""}),
    ("/zettelkasten/folders/create", {"folder": "sync"}),
    ("/zettelkasten/folders/rename", {"folder": "sync", "to": "consensus"}),
    ("/zettelkasten/folders/delete", {"folder": "sync"}),
]


@pytest.mark.parametrize(("path", "body"), ZETTELKASTEN_CHANGES)
@pytest.mark.parametrize(("status", "answer"), [(200, {"ok": True}), (409, {"code": "conflict", "message": "changed meanwhile"})])
def test_zettelkasten_changes_and_their_refusals_pass_through(monkeypatch, path, body, status, answer):
    host = serve_genai_host(monkeypatch, {f"POST {path}": (status, answer)})

    response = _client().post(f"/api/pi{path}", json=body)

    assert (response.status_code, response.json()) == (status, answer)
    assert json.loads(host.requests[0].content) == body
