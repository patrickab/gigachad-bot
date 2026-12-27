"""`/api/threads/legacy/...`: session files that are not threads, found under temp roots, without engine or owners.

The factory's records and the engine threads' session files lie in a temp Pi agent folder.
"""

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
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi"))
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


def write_session_file(path: Path, session_id: str, entries: list[dict]) -> None:
    header = {"type": "session", "version": 3, "id": session_id, "timestamp": "2026-11-01T10:00:00Z", "cwd": "/repo"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(entry) + "\n" for entry in [header, *entries]))


def message(entry_id: str, parent_id: str | None, role: str, content: list[dict], **fields: str) -> dict:
    body = {"role": role, "content": content, **fields}
    return {"type": "message", "id": entry_id, "parentId": parent_id, "message": body}


def text_message(entry_id: str, text: str) -> dict:
    return message(entry_id, None, "assistant", [{"type": "text", "text": text}])


class FactoryAgent:
    """An agent as the factory records it: a launch line, its folder's thread list and its threads' session files."""

    def __init__(self, tmp_path: Path, thread_ids: list[str]) -> None:
        self.session_id = str(uuid4())
        self.folder = tmp_path / "pi" / "factory" / "reviews" / self.session_id
        self.thread_root = tmp_path / "pi" / "sessions" / "--repo--"
        self.items_url = f"/api/threads/legacy/{self.session_id}/items"
        record = {"handle": "reviewer:1", "session": {"dir": str(self.folder), "id": self.session_id}}
        log = tmp_path / "pi" / "factory" / "agents" / f"task-{self.session_id}.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(record) + "\n")
        self.folder.mkdir(parents=True)
        (self.folder / "thread.json").write_text(json.dumps({self.session_id: thread_ids}))

    def write_thread(self, thread_id: str, entries: list[dict]) -> None:
        write_session_file(self.thread_root / f"2026_{thread_id}.jsonl", thread_id, entries)

    def write_own_file(self, entries: list[dict]) -> None:
        write_session_file(self.folder / f"2026_{self.session_id}.jsonl", self.session_id, entries)


FACTORY_LOG = {"type": "custom", "id": "f1", "parentId": None, "customType": "factory-state", "data": {}}


@pytest.mark.parametrize("has_own_log", [False, True])
def test_an_agent_with_threads_answers_their_messages_in_order(client, tmp_path, has_own_log):
    agent = FactoryAgent(tmp_path, ["first", "second"])
    call = {"type": "toolCall", "id": "c1", "name": "bash", "arguments": {"command": "ls"}}
    agent.write_thread(
        "first",
        [
            message("a1", None, "assistant", [call]),
            message("r1", "a1", "toolResult", [{"type": "text", "text": "file"}], toolCallId="c1"),
        ],
    )
    agent.write_thread("second", [text_message("a2", "approved")])
    if has_own_log:
        agent.write_own_file([FACTORY_LOG])

    answer = client.get(agent.items_url).json()

    assert [item["itemId"] for item in answer["items"]] == ["a1", "a2"]
    assert answer["items"][0]["result"]["content"] == "file"
    assert answer["complete"] is True


def test_a_recorded_agent_without_threads_answers_its_own_file(client, tmp_path):
    agent = FactoryAgent(tmp_path, [])
    agent.write_own_file([FACTORY_LOG])

    answer = client.get(agent.items_url).json()

    assert [item["kind"] for item in answer["items"]] == ["harness"]


def test_a_recorded_session_missing_from_its_folder_is_found_under_the_roots(client, tmp_path):
    agent = FactoryAgent(tmp_path, [])
    moved_file = tmp_path / "moved" / f"2026_{agent.session_id}.jsonl"
    write_session_file(moved_file, agent.session_id, [text_message("a1", "hello")])

    answer = client.get(agent.items_url).json()

    assert [item["itemId"] for item in answer["items"]] == ["a1"]


def test_a_read_after_a_held_item_spans_the_threads(client, tmp_path):
    agent = FactoryAgent(tmp_path, ["one", "two"])
    agent.write_thread("one", [text_message("a1", "first")])
    agent.write_thread("two", [text_message("a2", "second")])

    following = client.get(agent.items_url, params={"after": "a1"}).json()
    whole = client.get(agent.items_url, params={"after": "gone"}).json()

    assert ([item["itemId"] for item in following["items"]], following["after"]) == (["a2"], "a1")
    assert ([item["itemId"] for item in whole["items"]], whole["after"]) == (["a1", "a2"], None)


def test_a_thread_without_a_file_leaves_the_transcript_incomplete(client, tmp_path):
    agent = FactoryAgent(tmp_path, ["written", "unwritten"])
    agent.write_thread("written", [text_message("a1", "hello")])

    answer = client.get(agent.items_url).json()

    assert ([item["itemId"] for item in answer["items"]], answer["complete"]) == (["a1"], False)


def test_threads_without_any_file_are_told_apart_from_an_unknown_session(client, tmp_path):
    agent = FactoryAgent(tmp_path, ["unwritten"])
    agent.write_own_file([FACTORY_LOG])

    response = client.get(agent.items_url)
    unknown = client.get("/api/threads/legacy/unknown/items")

    assert response.status_code == 404
    assert response.json()["detail"] != unknown.json()["detail"]


def test_an_image_of_a_thread_message_is_served(client, tmp_path):
    agent = FactoryAgent(tmp_path, ["pictures"])
    image = {"type": "image", "data": base64.b64encode(PNG).decode(), "mimeType": "image/png"}
    agent.write_thread("pictures", [message("u1", None, "user", [image])])

    url = client.get(agent.items_url).json()["items"][0]["images"][0]["url"]

    assert client.get(url).content == PNG


def test_a_thread_the_record_does_not_name_is_not_reached_through_it(client, tmp_path):
    agent = FactoryAgent(tmp_path, ["recorded"])
    agent.write_thread("recorded", [text_message("a1", "mine")])
    agent.write_thread("unrecorded", [message("u9", None, "user", [{"type": "text", "text": "secret"}])])

    items = client.get(agent.items_url).json()["items"]

    assert [item["itemId"] for item in items] == ["a1"]


def test_the_image_route_answers_the_stored_bytes_and_type(client):
    response = client.get(f"/api/threads/legacy/{SESSION_ID}/images/u1/0")

    assert response.status_code == 200
    assert response.content == PNG
    assert response.headers["content-type"] == "image/png"
    assert response.headers["content-security-policy"] == "sandbox"
    assert client.get(f"/api/threads/legacy/{SESSION_ID}/images/u1/1").status_code == 404
