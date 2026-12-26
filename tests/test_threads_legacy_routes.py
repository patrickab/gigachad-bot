"""`/api/threads/legacy/...`: session files that are not threads, found under temp roots, without engine or owners."""

import base64
import json
from pathlib import Path
from uuid import uuid4

import pytest

from backend.identity import RequestIdentity, get_request_identity
from backend.routes import threads
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

SESSION_ID = "01a00000-0000-7000-8000-00000000000a"
PNG = b"\x89PNG\r\n\x1a\nfake"
ENTRIES = [
    {"type": "session", "version": 3, "id": SESSION_ID, "timestamp": "2026-11-01T10:00:00Z", "cwd": "/repo"},
    {
        "type": "message",
        "id": "u1",
        "parentId": None,
        "message": {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "image", "data": base64.b64encode(PNG).decode(), "mimeType": "image/png"},
            ],
        },
    },
]


@pytest.fixture
def client(tmp_path: Path):
    session_file = tmp_path / "factory" / "task" / "session.jsonl"
    session_file.parent.mkdir(parents=True)
    session_file.write_text("".join(json.dumps(entry) + "\n" for entry in ENTRIES))
    identity = RequestIdentity(uuid4(), "someone@example.test", None, has_host_access=True)
    return route_client(threads.router, overrides={get_request_identity: identity, threads.session_roots: (tmp_path,)})


def test_items_of_a_session_file_under_the_roots(client):
    response = client.get(f"/api/threads/legacy/{SESSION_ID}/items")

    assert response.status_code == 200
    assert response.json() == {
        "items": [
            {
                "itemId": "u1",
                "kind": "user",
                "text": "hi",
                "images": [{"url": f"/api/threads/legacy/{SESSION_ID}/images/u1/0", "mimeType": "image/png"}],
                "contextLabels": [],
            }
        ],
        "complete": True,
        "after": None,
    }


def test_a_reader_gets_only_what_follows_the_item_it_holds(client, tmp_path):
    reply = {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}
    with (tmp_path / "factory" / "task" / "session.jsonl").open("a") as session:
        session.write(json.dumps({"type": "message", "id": "a1", "parentId": "u1", "message": reply}) + "\n")
    url = f"/api/threads/legacy/{SESSION_ID}/items"

    following = client.get(url, params={"after": "u1"}).json()
    whole = client.get(url, params={"after": "gone"}).json()

    assert ([item["text"] for item in following["items"]], following["after"]) == (["hello"], "u1")
    assert ([item["text"] for item in whole["items"]], whole.get("after")) == (["hi", "hello"], None)


def test_an_unknown_session_answers_404(client):
    assert client.get("/api/threads/legacy/unknown/items").status_code == 404


def test_the_image_route_answers_the_stored_bytes_and_type(client):
    response = client.get(f"/api/threads/legacy/{SESSION_ID}/images/u1/0")

    assert response.status_code == 200
    assert response.content == PNG
    assert response.headers["content-type"] == "image/png"
    assert response.headers["content-security-policy"] == "sandbox"
    assert client.get(f"/api/threads/legacy/{SESSION_ID}/images/u1/1").status_code == 404
