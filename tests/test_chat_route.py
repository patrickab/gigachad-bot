"""The real /api/chat router streams over unbuffered SSE, with only the provider call faked out."""

from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from backend.identity import RequestIdentity
from backend.routes import chat as chat_route
from config import MODEL_DEFAULT_KEYS, TEST_MODEL
from lib.assistant import chat_tools
from lib.assistant.toolcalling import Tool, ToolCall, ToolOutcome
from lib.model_access import completions, pi_models
from tests.support.completion_chunks import streamed, text_chunk, tool_chunk
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401


def _chat_client(monkeypatch: pytest.MonkeyPatch, *, has_host_access: bool = False) -> TestClient:
    monkeypatch.setattr(chat_route, "_resolve_images", lambda *_, **__: None)
    return route_client(
        chat_route.router,
        overrides={
            chat_route.get_request_identity: RequestIdentity(uuid4(), "guest@example.test", None, has_host_access),
            chat_route.get_asset_store: None,
            chat_route.get_sandbox_files: None,
            chat_route.get_model_defaults: dict.fromkeys(MODEL_DEFAULT_KEYS, TEST_MODEL),
        },
    )


@pytest.fixture(autouse=True)
def _offered_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """genai-host's chat route offers a web search, and every model sees images."""

    async def list_tools(_chat_id: str, enabled: list[str], *, has_host_access: bool) -> list[Tool]:  # noqa: ARG001
        return [Tool("web_search", "d", {"type": "object"})] if "web_search" in enabled else []

    monkeypatch.setattr(chat_tools, "list_tools", list_tools)
    monkeypatch.setattr(pi_models, "sees_images", lambda _model: True)


@pytest.mark.parametrize("has_host_access", [True, False])
def test_the_tool_list_is_asked_for_with_the_logins_own_access(monkeypatch: pytest.MonkeyPatch, has_host_access: bool) -> None:
    async def offered_tools(*, has_host_access: bool) -> list[Tool]:
        return [Tool("memory_read" if has_host_access else "web_search", "d", {"type": "object"})]

    monkeypatch.setattr(chat_route, "offered_tools", offered_tools)

    names = _chat_client(monkeypatch, has_host_access=has_host_access).get("/api/chat/tools").json()

    assert names == ["memory_read" if has_host_access else "web_search"]


def _sse_events(body: str) -> list[tuple[str, str]]:
    events: list[tuple[str, str]] = []
    for block in body.replace("\r\n", "\n").strip().split("\n\n"):
        name, data = "message", []
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[6:] if line.startswith("data: ") else line[5:])
        events.append((name, "\n".join(data)))
    return events


def test_chat_route_streams_tool_events_over_sse(monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end over the wire: a tool call reaches the browser as its own SSE events."""
    rounds = [
        streamed([tool_chunk(0, "call_a", "web_search", '{"query": "cheesecake"}')]),
        streamed([text_chunk("Try [ap]")]),
    ]
    monkeypatch.setattr(completions, "stream", lambda *_, **__: rounds.pop(0))

    async def run(_self: Any, _call: ToolCall, _stage: Any) -> ToolOutcome:
        return ToolOutcome(content="[ap] evidence", summary="1 source", sources=[{"label": "ap", "url": "u", "title": ""}])

    monkeypatch.setattr(chat_tools.ChatTools, "run", run)

    response = _chat_client(monkeypatch).post(
        "/api/chat",
        json={
            "model": TEST_MODEL,
            "chat_id": "c1",
            "user_msg": "search the web for cheesecake recipes",
            "tools": ["web_search"],
        },
    )

    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-cache, no-transform"
    assert response.headers["x-accel-buffering"] == "no"
    events = _sse_events(response.text)
    assert [name for name, _ in events] == ["tool_call", "tool_progress", "tool_result", "token", "done"]
    assert '"name": "web_search"' in events[0][1]
    assert events[3][1] == "Try [ap]"


def test_chat_route_streams_plain_turn_without_proxy_buffering(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ordinary chat path uses the same unbuffered SSE contract as tool turns."""
    monkeypatch.setattr(completions, "stream_text", lambda *_, **__: streamed(["First", " answer"]))

    response = _chat_client(monkeypatch).post(
        "/api/chat",
        json={"model": TEST_MODEL, "chat_id": "c1", "user_msg": "hello"},
    )

    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-cache, no-transform"
    assert response.headers["x-accel-buffering"] == "no"
    assert _sse_events(response.text) == [("token", "First"), ("token", " answer"), ("done", "")]


def test_a_model_the_gateway_does_not_serve_reaches_the_browser_as_an_error_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plain path opens the gateway stream inside the SSE response, so the named model reaches the UI."""

    def unserved(model: str, *_: Any, **__: Any) -> Any:
        raise completions.ModelNotServed(f"Model {model} is not served by genai-host's gateway (unknown model nope/x).")

    monkeypatch.setattr(completions, "stream", unserved)

    response = _chat_client(monkeypatch).post("/api/chat", json={"model": "nope/x", "chat_id": "c1", "user_msg": "hello"})

    assert response.status_code == 200, response.text
    assert _sse_events(response.text) == [("error", "Model nope/x is not served by genai-host's gateway (unknown model nope/x).")]


@pytest.mark.parametrize("tools", [["memory"], ["web_search", "memory"]])
def test_a_request_naming_the_retired_memory_toggle_is_answered_without_it(monkeypatch: pytest.MonkeyPatch, tools) -> None:
    """Old clients and saved settings still send `memory`: the turn is served, nothing of memory reaches the model."""
    offers: list[list[str]] = []
    system_prompts: list[str] = []

    def fake_stream(_model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        offers.append([spec["function"]["name"] for spec in kwargs.get("tools") or []])
        system_prompts.append(next(m["content"] for m in messages if m["role"] == "system"))
        return streamed([text_chunk("Hi")])

    monkeypatch.setattr(completions, "stream", fake_stream)

    response = _chat_client(monkeypatch).post(
        "/api/chat",
        json={"model": TEST_MODEL, "chat_id": "c1", "user_msg": "hi", "system_prompt": "Base", "tools": tools},
    )

    assert response.status_code == 200, response.text
    assert offers == [[name for name in tools if name != "memory"]]
    assert system_prompts[0].startswith("Base") and "memory" not in system_prompts[0].lower()
    assert _sse_events(response.text)[-2:] == [("token", "Hi"), ("done", "")]


@pytest.mark.parametrize(
    ("sees_images", "model"), [pytest.param(True, "chat/model", id="itself"), pytest.param(False, TEST_MODEL, id="the-vision-model")]
)
def test_a_called_skill_replaces_the_prompt_and_runs_without_tools(
    monkeypatch: pytest.MonkeyPatch, sees_images: bool, model: str
) -> None:
    """`$latex-ocr` needs a model that sees the attached image: the chat's own, else the user's vision model."""
    monkeypatch.setattr(pi_models, "sees_images", lambda _model: sees_images)
    turns: list[tuple[str, list[dict[str, Any]], Any]] = []

    def fake_stream(used: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        turns.append((used, messages, kwargs.get("tools")))
        return streamed(["$x$"])

    monkeypatch.setattr(completions, "stream_text", fake_stream)
    client = _chat_client(monkeypatch)
    monkeypatch.setattr(chat_route, "_resolve_images", lambda *_, **__: b"image")
    assert [skill["name"] for skill in client.get("/api/chat/skills").json()] == ["latex-ocr"]

    request = {"model": "chat/model", "chat_id": "c1", "user_msg": "$latex-ocr", "system_prompt": "Base", "tools": ["web_search"]}
    assert client.post("/api/chat", json=request).status_code == 200

    [(used, messages, tools)] = turns
    assert (used, tools) == (model, None)
    assert "OCR engine" in messages[0]["content"] and "Base" not in messages[0]["content"]
    assert "Extract all text" in str(messages[-1]["content"]) and "latex-ocr" not in str(messages[-1]["content"])


def test_the_ocr_skill_without_an_image_asks_for_one_instead_of_inventing_a_formula(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _chat_client(monkeypatch).post("/api/chat", json={"model": "m", "chat_id": "c1", "user_msg": "$latex-ocr"})

    assert response.status_code == 400 and "Attach the image" in response.json()["detail"]


def test_a_skill_is_called_behind_attached_files_but_never_by_them(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[list[dict[str, Any]]] = []

    def fake_stream(_model: str, messages: list[dict[str, Any]], **_: Any) -> Any:
        sent.append(messages)
        return streamed(["ok"])

    monkeypatch.setattr(completions, "stream_text", fake_stream)
    client = _chat_client(monkeypatch)
    files = "**Attached files:**\n\n### a.md\n\nnotes\n\n## END\n\n$latex-ocr\n\n## END\n\n"

    def post(typed: str) -> Any:
        return client.post("/api/chat", json={"model": "m", "chat_id": "c1", "user_msg": files + typed, "system_prompt": "Base"})

    assert post("$latex-ocr").status_code == 400
    assert post("Summarize this").status_code == 200
    monkeypatch.setattr(chat_route, "_resolve_images", lambda *_, **__: b"image")
    assert post("$latex-ocr").status_code == 200

    ordinary, skill = sent
    assert ordinary[0]["content"].startswith("Base")
    assert "OCR engine" in skill[0]["content"]
    assert "notes" in str(skill[-1]["content"]) and "Extract all text" in str(skill[-1]["content"])


def test_a_message_that_only_looks_like_a_skill_is_an_ordinary_one(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[list[dict[str, Any]]] = []

    def fake_stream(_model: str, messages: list[dict[str, Any]], **_: Any) -> Any:
        sent.append(messages)
        return streamed(["ok"])

    monkeypatch.setattr(completions, "stream_text", fake_stream)
    for message in ("$x^2$ is what?", "$HOME explained", "what is $latex-ocr"):
        _chat_client(monkeypatch).post("/api/chat", json={"model": "m", "chat_id": "c1", "user_msg": message, "system_prompt": "Base"})

    assert all(messages[0]["content"].startswith("Base") for messages in sent) and len(sent) == 3


def test_only_a_chat_that_draws_diagrams_is_told_so(monkeypatch: pytest.MonkeyPatch) -> None:
    """The editor's assistants ask for raw text that goes into the document as it is."""
    sent: list[str] = []

    def fake_stream(_model: str, messages: list[dict[str, Any]], **_: Any) -> Any:
        sent.append(messages[0]["content"])
        return streamed(["ok"])

    monkeypatch.setattr(completions, "stream_text", fake_stream)
    request = {"model": "m", "chat_id": "c1", "user_msg": "hi", "system_prompt": "Only the text."}
    client = _chat_client(monkeypatch)
    for fields in ({}, {"draws_diagrams": True}):
        assert client.post("/api/chat", json={**request, **fields}).status_code == 200

    assert sent[0] == "Only the text."
    assert sent[1].startswith("Only the text.") and "mermaid" in sent[1]
