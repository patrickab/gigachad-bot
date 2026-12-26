"""The real /api/chat router streams over unbuffered SSE, with only the provider call faked out."""

from typing import Any

from fastapi.testclient import TestClient
import pytest

from backend.routes import chat as chat_route
from config import MODEL_DEFAULT_KEYS, TEST_MODEL
from lib.assistant import toolcalling, tools
from lib.model_access import completions
from tests.support.completion_chunks import streamed, text_chunk, tool_chunk
from tests.support.routes import route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401


def _chat_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(chat_route, "_resolve_images", lambda *_, **__: None)
    return route_client(
        chat_route.router,
        overrides={
            chat_route.get_asset_store: None,
            chat_route.get_sandbox_service: None,
            chat_route.get_model_defaults: dict.fromkeys(MODEL_DEFAULT_KEYS, TEST_MODEL),
        },
    )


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

    async def fake_execute(*_: Any, **__: Any) -> toolcalling.ToolOutcome:
        return toolcalling.ToolOutcome(content="[ap] evidence", summary="1 sources", sources=[{"label": "ap", "url": "u"}])

    monkeypatch.setattr(tools.BUILTIN_TOOLS, "execute", fake_execute)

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
    assert [name for name, _ in events] == ["tool_call", "tool_progress", "tool_progress", "tool_result", "token", "done"]
    assert '"name": "web_search"' in events[0][1]
    assert events[4][1] == "Try [ap]"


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
