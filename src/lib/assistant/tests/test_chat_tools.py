"""The chat's tools over genai-host's chat route: what is asked of it, and what model and browser get of its answers."""

import json
from typing import Any

import httpx
import pytest

from lib.assistant import chat_tools
from lib.assistant.chat_tools import ChatTools, ToolOptions
from lib.assistant.toolcalling import ToolCall, ToolOutcome
from lib.model_access import genai_host

FIGURE = {"data": [{"type": "bar"}]}


class ToolServer:
    """Answers every message with *result*, or with what *respond* makes of it, and records the messages and the chat they name."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.result: dict[str, Any] = {}
        self.respond: Any = lambda _message: self.result
        self.error: dict[str, Any] | None = None
        self.as_event_stream = False
        self.sent: list[dict[str, Any]] = []
        self.chats: list[str] = []
        monkeypatch.setattr(genai_host, "send_request", self._send)

    async def _send(self, method: str, path: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float) -> httpx.Response:
        assert (method, path) == ("POST", "/tools/chat") and timeout > 0
        self.sent.append(json)
        self.chats.append(headers["Harness-Bridge-Session"])
        answer = {"jsonrpc": "2.0", "id": 1, **({"error": self.error} if self.error else {"result": self.respond(json)})}
        return self._response(answer)

    def _response(self, answer: dict[str, Any]) -> httpx.Response:
        if self.as_event_stream:
            text = f"event: message\ndata: {json.dumps(answer, ensure_ascii=False)}\r\n\r\n"
            return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=answer)


class Figures:
    """Stores nothing but the figures it was given."""

    def __init__(self) -> None:
        self.stored: list[dict[str, Any]] = []

    async def store_figure(self, figure: dict[str, Any]) -> str:
        self.stored.append(figure)
        return "sandbox/assets/f"


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> ToolServer:
    return ToolServer(monkeypatch)


def chat(*, sees_images: bool = True, **options: str) -> ChatTools:
    return ChatTools("Chat ä/1", ToolOptions(**options), Figures(), sees_images)  # type: ignore[arg-type]


async def call(tools: ChatTools, name: str, **arguments: Any) -> ToolOutcome:
    return await tools.run(ToolCall("t1", name, arguments), lambda _label: None)


def text(value: str) -> dict[str, str]:
    return {"type": "text", "text": value}


@pytest.mark.parametrize("as_event_stream", [False, True])
async def test_only_the_enabled_tools_are_offered(server: ToolServer, as_event_stream: bool) -> None:
    server.as_event_stream = as_event_stream
    listed = [{"name": name, "description": "d", "inputSchema": {"type": "object"}} for name in ("web_search", "show_plot")]
    server.result = {"tools": listed}

    offered = await chat_tools.list_tools("Chat ä/1", ["show_plot", "workspace_agent"])

    assert [tool.name for tool in offered] == ["show_plot"]
    # A header carries ASCII only
    assert server.chats == ["Chat%20%C3%A4%2F1"]
    assert await chat_tools.list_tools("c", []) == [] and len(server.sent) == 1


async def test_a_page_with_unicode_line_separators_arrives_whole(server: ToolServer) -> None:
    server.as_event_stream = True
    page = "one\u2028two\u2029three\u0085four"
    server.result = {"content": [text(page)]}

    outcome = await chat().run(ToolCall("a", "web_fetch", {"url": "https://example.com"}), lambda _: None)

    assert outcome.error is None and page in outcome.content


async def test_sources_get_labels_that_stay_unique_across_a_turn(server: ToolServer) -> None:
    tools = chat(search_system_instructions="Prefer papers")
    server.result = {
        "content": [text("found")],
        "structuredContent": {"sources": [{"title": "A", "url": "https://arxiv.org/1"}, {"title": "B", "url": "https://arxiv.org/2"}]},
    }
    first = await call(tools, "web_search", query="x")
    server.result = {"content": [text("page")]}
    fetched = await call(tools, "web_fetch", url="https://arxiv.org/2")
    other = await call(tools, "web_fetch", url="https://www.example.com/")

    assert [source["label"] for source in first.sources] == ["arxiv", "arxiv-2"]
    assert (first.summary, fetched.summary) == ("2 sources", "1 source")
    assert [source["label"] for source in [*fetched.sources, *other.sources]] == ["arxiv-2", "example"]
    assert first.content.startswith("Prefer papers") and "[arxiv-2] https://arxiv.org/2" in first.content


@pytest.mark.parametrize(
    ("setting", "arguments", "expected"),
    [
        ("", {"query": "x"}, {"query": "x"}),
        ("site:a.org -b.com", {"query": "x"}, {"query": "x", "domainFilter": ["a.org", "-b.com"]}),
        ("physics a.org", {"queries": ["x", "y"]}, {"queries": ["physics x", "physics y"], "domainFilter": ["a.org"]}),
    ],
)
async def test_the_domain_setting_narrows_every_search(
    server: ToolServer, setting: str, arguments: dict[str, Any], expected: dict[str, Any]
) -> None:
    server.result = {"content": [text("found")], "structuredContent": {"sources": []}}
    await call(chat(search_domain=setting), "web_search", **arguments)
    assert server.sent[0]["params"] == {"name": "web_search", "arguments": expected}


async def test_a_draft_goes_to_a_model_that_sees_it_and_a_shown_plot_to_the_browser(server: ToolServer) -> None:
    tools = chat()
    server.result = {"content": [text("your draft"), {"type": "image", "mimeType": "image/png", "data": "AAAA"}]}
    draft = await call(tools, "show_plot", show=False)
    server.result = {"content": [text("shown")], "structuredContent": {"title": "Sine", "script": "fig", "figure": FIGURE}}
    shown = await call(tools, "show_plot", show=True)

    assert (draft.content, draft.images, draft.detail) == ("your draft", ["data:image/png;base64,AAAA"], {})
    assert shown.detail == {"title": "Sine", "script": "fig", "figureAsset": "sandbox/assets/f", "isUnseen": False}
    assert tools.files.stored == [FIGURE]  # type: ignore[attr-defined]


async def test_a_plot_its_model_keeps_changing_is_shown_after_three_drafts(server: ToolServer) -> None:
    drafted = {"content": [text("your draft")]}
    shown = {"content": [text("shown")], "structuredContent": {"title": "Sine", "script": "v4", "figure": FIGURE}}
    seen: set[str] = set()

    def respond(message: dict[str, Any]) -> dict[str, Any]:
        arguments = message["params"]["arguments"]
        is_shown = arguments["show"] and arguments["script"] in seen
        seen.add(arguments["script"])
        return shown if is_shown else drafted

    server.respond = respond
    tools = chat()
    outcomes = [await call(tools, "show_plot", script=f"v{number}", show=number > 1) for number in range(1, 6)]

    assert [bool(outcome.detail) for outcome in outcomes] == [False, False, False, True, False]


async def test_a_plot_left_as_a_draft_is_shown_when_the_answer_ends(server: ToolServer, monkeypatch: pytest.MonkeyPatch) -> None:
    shown = {"content": [text("shown")], "structuredContent": {"title": "Sine", "script": "fig", "figure": FIGURE}}

    def respond(message: dict[str, Any]) -> dict[str, Any]:
        if message["method"] == "tools/list":
            return {"tools": []}
        return shown if message["params"]["arguments"]["show"] else {"content": [text("your draft")]}

    async def turn(*, run: Any, **_: Any) -> Any:
        await run(ToolCall("p", "show_plot", {"script": "fig", "show": False}), lambda _label: None)
        yield ("token", "As the plot shows")

    server.respond = respond
    monkeypatch.setattr(chat_tools, "stream_tool_turn", turn)
    events = [event async for event in chat_tools.stream_chat_with_tools(chat(), enabled=["show_plot"])]

    assert [name for name, _ in events] == ["token", "tool_call", "tool_result"]
    assert events[1][1]["id"] == events[2][1]["id"] != "p" and events[2][1]["detail"]["title"] == "Sine"


async def test_every_plot_left_as_a_draft_is_shown_and_a_failing_one_does_not_fail_the_answer(
    server: ToolServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def respond(message: dict[str, Any]) -> dict[str, Any]:
        if message["method"] == "tools/list":
            return {"tools": []}
        arguments = message["params"]["arguments"]
        if not arguments["show"]:
            return {"content": [text("your draft")]}
        if arguments["title"] == "Broken":
            raise RuntimeError("the tool server is gone")
        return {"content": [text("shown")], "structuredContent": {"title": arguments["title"], "script": "fig", "figure": FIGURE}}

    async def turn(*, run: Any, **_: Any) -> Any:
        for title, show in [("Broken", False), ("A", False), ("B", False), ("C", False), ("B", True)]:
            await run(ToolCall(f"{title}{show}", "show_plot", {"title": title, "script": "fig", "show": show}), lambda _label: None)
        yield ("token", "answer")

    server.respond = respond
    monkeypatch.setattr(chat_tools, "stream_tool_turn", turn)
    events = [event async for event in chat_tools.stream_chat_with_tools(chat(), enabled=["show_plot"])]

    assert [payload["detail"]["title"] for name, payload in events if name == "tool_result"] == ["A", "C"]


async def test_a_plot_left_as_a_draft_is_shown_although_the_server_lost_the_draft(server: ToolServer) -> None:
    drafted = {"content": [text("your draft")]}
    shown = {"content": [text("shown")], "structuredContent": {"title": "Sine", "script": "fig", "figure": FIGURE}}
    server.result = drafted
    tools = chat()
    await call(tools, "show_plot", title="Sine", script="fig", show=False)
    answers = iter([drafted, shown])
    server.respond = lambda _message: next(answers)

    assert [outcome.summary async for _, outcome in tools.show_pending_plots()] == ["Sine"]


async def test_drafts_of_one_plot_do_not_use_up_those_of_another(server: ToolServer) -> None:
    server.result = {"content": [text("your draft")]}
    tools = chat()
    for number in range(3):
        await call(tools, "show_plot", title="A", script=f"a{number}", show=False)
    server.sent.clear()
    await call(tools, "show_plot", title="B", script="b", show=False)

    assert [message["params"]["arguments"]["show"] for message in server.sent] == [False]


async def test_a_model_without_sight_is_told_so_and_its_plot_is_marked(server: ToolServer) -> None:
    tools = chat(sees_images=False)
    server.result = {"content": [text("look at it"), {"type": "image", "mimeType": "image/png", "data": "AAAA"}]}
    draft = await call(tools, "show_plot", show=False)
    server.result = {"content": [text("shown")], "structuredContent": {"title": "Sine", "script": "fig", "figure": FIGURE}}

    assert (draft.images, draft.content) == ([], chat_tools.UNSEEN_DRAFT)
    assert (await call(tools, "show_plot", show=True)).detail["isUnseen"] is True


async def test_a_failed_tool_and_a_refused_message_are_told_apart(server: ToolServer) -> None:
    server.result = {"content": [text("NameError: np")], "isError": True}
    failed = await call(chat(), "show_plot")
    assert (failed.error, failed.content, failed.summary) == ("NameError: np", "NameError: np", "Failed")

    server.error = {"code": -32602, "message": "unknown tool"}
    with pytest.raises(chat_tools.ChatToolError, match="unknown tool"):
        await call(chat(), "terminal")
