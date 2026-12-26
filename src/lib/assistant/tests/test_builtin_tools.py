"""Built-in tools: the workspace agent, web search, the OCR card."""

import base64
from typing import Any

import httpx
import pytest

from config import TEST_MODEL
from lib.assistant import toolcalling, tools
from lib.assistant.tool_context import ToolContext, ToolOptions
from lib.model_access import completions
from tests.support.assistant import SandboxServiceStub, collect_tool_turn
from tests.support.completion_chunks import streamed, text_chunk, tool_chunk


@pytest.mark.asyncio
async def test_workspace_agent_result_carries_sandbox_state_to_the_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only sandbox-backed tools attach a `sandbox` payload; ordinary tools leave it null."""
    rounds = [
        streamed([tool_chunk(0, "call_1", "workspace_agent", '{"prompt": "write a script"}')]),
        streamed([text_chunk("OK")]),
    ]
    monkeypatch.setattr(completions, "stream", lambda *_, **__: rounds.pop(0))

    events = await collect_tool_turn(enabled=["workspace_agent"], chat_id="chat-1", sandbox_service=SandboxServiceStub("unused"))
    (result,) = [data for name, data in events if name == "tool_result"]

    assert result["name"] == "workspace_agent"
    assert result["sandbox"]["status"] == "completed"
    assert result["sandbox"]["workspace_changed"] is True

    rounds = [
        streamed([tool_chunk(0, "call_2", "web_search", '{"query": "x"}')]),
        streamed([text_chunk("OK")]),
    ]

    async def fake_execute(*_: Any, **__: Any) -> toolcalling.ToolOutcome:
        return toolcalling.ToolOutcome(content="evidence", summary="1 sources")

    monkeypatch.setattr(tools.BUILTIN_TOOLS, "execute", fake_execute)

    events = await collect_tool_turn(enabled=["web_search"], chat_id="chat-1", sandbox_service=SandboxServiceStub("unused"))
    (result,) = [data for name, data in events if name == "tool_result"]

    assert result["sandbox"] is None


@pytest.mark.asyncio
async def test_workspace_agent_without_a_sandbox_service_degrades_instead_of_raising() -> None:
    """A missing sandbox must become a tool error the model can talk about, never a dead stream."""
    ctx = ToolContext(model=TEST_MODEL, opts=ToolOptions(), chat_id="chat-1", sandbox_service=None)

    outcome = await tools.BUILTIN_TOOLS.execute("workspace_agent", {"prompt": "do work"}, ctx)

    assert outcome.error is not None
    assert outcome.content


@pytest.fixture
def brave_requests(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Answer every Brave request with one source and collect the request bodies."""
    requests: list[dict[str, Any]] = []

    async def post(_client: httpx.AsyncClient, url: str, *, json: dict[str, Any], **_: Any) -> httpx.Response:
        requests.append(json)
        source = {"url": "https://example.org", "title": "Example", "snippets": ["evidence"]}
        return httpx.Response(200, json={"grounding": {"generic": [source]}}, request=httpx.Request("POST", url))

    monkeypatch.setenv("BRAVE_API_KEY", "test-key")
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    return requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "url_limit"),
    [({}, 8), ({"complexity": "easy"}, 4), ({"complexity": "medium"}, 8), ({"complexity": "complex"}, 16)],
)
async def test_web_search_complexity_decides_the_search_depth_without_a_model_call(
    monkeypatch: pytest.MonkeyPatch, brave_requests: list[dict[str, Any]], arguments: dict[str, str], url_limit: int
) -> None:
    model_calls: list[str] = []
    monkeypatch.setattr(completions, "text", lambda model, *_, **__: model_calls.append(model))
    monkeypatch.setattr(completions, "stream", lambda model, *_, **__: model_calls.append(model))
    context = ToolContext(model=TEST_MODEL, opts=ToolOptions())

    outcome = await tools.BUILTIN_TOOLS.execute("web_search", {"query": "brave llm context", **arguments}, context)

    assert outcome.error is None
    assert model_calls == []
    assert [(request["q"], request["maximum_number_of_urls"]) for request in brave_requests] == [("brave llm context", url_limit)]


@pytest.mark.asyncio
async def test_web_search_refuses_an_unknown_complexity(brave_requests: list[dict[str, Any]]) -> None:
    context = ToolContext(model=TEST_MODEL, opts=ToolOptions())

    outcome = await tools.BUILTIN_TOOLS.execute("web_search", {"query": "x", "complexity": "huge"}, context)

    assert outcome.error is not None
    assert brave_requests == []


@pytest.mark.asyncio
async def test_latex_ocr_tool_uses_the_vision_model_for_attached_images(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_text(model: str, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        calls.append({"model": model, "messages": messages, **kwargs})
        return "$a^2 + b^2 = c^2$"

    monkeypatch.setattr(completions, "text", fake_text)
    context = ToolContext(
        model=TEST_MODEL,
        vision_model="provider/vision",
        opts=ToolOptions(),
        img=b"image-bytes",
    )

    outcome = await tools.BUILTIN_TOOLS.execute("latex_ocr", {}, context)

    assert outcome.detail["text"] == "$a^2 + b^2 = c^2$"
    assert calls[0]["model"] == "provider/vision"
    image_url = calls[0]["messages"][-1]["content"][-1]["image_url"]["url"]
    assert image_url == f"data:image/jpeg;base64,{base64.b64encode(b'image-bytes').decode()}"
