import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from lib.assistant import chat_tools
from lib.assistant.chat_skills import split_attached_files
from lib.assistant.chat_tools import ChatTools, ToolOptions
from lib.assistant.toolcalling import ToolCall, ToolOutcome
from lib.model_access import genai_host

FIGURE = {"data": [{"type": "bar"}]}
# Shared with the frontend, which builds the messages.
CASES_FILE = Path(__file__).parents[4] / "src/frontend/features/chat/__tests__/attachedFilesCases.json"
ATTACHED_FILES_CASES = json.loads(CASES_FILE.read_text(encoding="utf-8"))


class ToolServer:
    """Answers every message with *result*, or with what *respond* makes of it, and records what it was sent."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.result: dict[str, Any] = {}
        self.respond: Any = lambda _message: self.result
        self.error: dict[str, Any] | None = None
        self.as_event_stream = False
        self.sent: list[dict[str, Any]] = []
        self.chats: list[str] = []
        self.host_access: list[str | None] = []
        monkeypatch.setattr(genai_host, "send_request", self._send)

    async def _send(self, method: str, path: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float) -> httpx.Response:
        assert (method, path) == ("POST", "/tools/chat") and timeout > 0
        self.sent.append(json)
        self.chats.append(headers["Harness-Bridge-Session"])
        self.host_access.append(headers.get("Gigachad-Host-Access"))
        answer = {"jsonrpc": "2.0", "id": 1, **({"error": self.error} if self.error else {"result": self.respond(json)})}
        return self._response(answer)

    def _response(self, answer: dict[str, Any]) -> httpx.Response:
        if self.as_event_stream:
            text = f"event: message\ndata: {json.dumps(answer, ensure_ascii=False)}\r\n\r\n"
            return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=answer)


class Figures:
    def __init__(self) -> None:
        self.stored: list[dict[str, Any]] = []

    async def store_figure(self, figure: dict[str, Any]) -> str:
        self.stored.append(figure)
        return "sandbox/assets/f"

    async def store_image(self, png: bytes) -> str:
        return f"sandbox/assets/{png.decode()}"


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> ToolServer:
    return ToolServer(monkeypatch)


def chat(*, sees_images: bool = True, files: Figures | None = None, **options: str) -> ChatTools:
    return ChatTools("Chat ä/1", ToolOptions(**options), files or Figures(), sees_images, has_host_access=False)


async def call(tools: ChatTools, name: str, **arguments: Any) -> ToolOutcome:
    return await tools.run(ToolCall("t1", name, arguments), lambda _label: None)


def text(value: str) -> dict[str, str]:
    return {"type": "text", "text": value}


SHOWN = {"content": [text("shown")], "structuredContent": {"title": "Sine", "script": "fig", "figure": FIGURE}}


def drafted(number: int) -> dict[str, Any]:
    image = {"type": "image", "mimeType": "image/png", "data": "cG5n"}
    return {"content": [text("your draft"), image], "structuredContent": {"draft": number, "title": "Sine", "script": "fig"}}


@pytest.mark.parametrize("case", ATTACHED_FILES_CASES, ids=lambda case: case["name"])
def test_a_message_is_split_into_its_attached_files_and_the_typed_text(case: dict[str, Any]) -> None:
    attached_files, typed_text = split_attached_files(case["message"])

    assert typed_text == case["text"]
    assert attached_files.removesuffix("\n\n") == case["block"]


@pytest.mark.parametrize("as_event_stream", [False, True])
async def test_only_the_enabled_tools_are_offered(server: ToolServer, as_event_stream: bool) -> None:
    server.as_event_stream = as_event_stream
    listed = [{"name": name, "description": "d", "inputSchema": {"type": "object"}} for name in ("web_search", "show_plot")]
    server.result = {"tools": listed}

    offered = await chat_tools.list_tools("Chat ä/1", ["show_plot", "workspace_agent"], has_host_access=False)

    assert [tool.name for tool in offered] == ["show_plot"]
    # A header carries ASCII only
    assert server.chats == ["Chat%20%C3%A4%2F1"]
    assert await chat_tools.list_tools("c", [], has_host_access=True) == [] and len(server.sent) == 1


@pytest.mark.parametrize(("has_host_access", "header"), [(True, "1"), (False, None)])
async def test_every_message_names_a_login_with_host_access(server: ToolServer, has_host_access: bool, header: str | None) -> None:
    server.respond = lambda message: {"tools": []} if message["method"] == "tools/list" else {"content": [text("a note")]}
    tools = ChatTools("c", ToolOptions(), Figures(), sees_images=True, has_host_access=has_host_access)

    await chat_tools.list_tools("c", ["memory_read"], has_host_access=has_host_access)
    await call(tools, "memory_read", topics=["x"])

    assert server.host_access == [header, header]


@pytest.mark.parametrize("sees_images", [True, False])
async def test_a_tool_without_handling_of_its_own_runs_with_its_text_and_images(server: ToolServer, sees_images: bool) -> None:
    server.result = {"content": [text("two notes"), {"type": "image", "mimeType": "image/jpeg", "data": "cG5n"}]}

    outcome = await call(chat(sees_images=sees_images), "new_tool", path="x")

    assert outcome.content.startswith("two notes") and "WEB EVIDENCE" not in outcome.content
    assert ("cannot see" in outcome.content) is not sees_images
    assert outcome.images == (["data:image/jpeg;base64,cG5n"] if sees_images else [])
    assert outcome.detail == {"text": "two notes"} and outcome.sources == [] and outcome.error is None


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


async def test_model_and_user_get_the_draft_and_the_user_the_shown_figure(server: ToolServer) -> None:
    files = Figures()
    tools = chat(files=files)
    server.result = drafted(1)
    draft = await call(tools, "show_plot", title="Sine", script="fig")
    server.result = SHOWN
    shown = await call(tools, "show_plot", draft=1)

    assert (draft.content, draft.summary, draft.images) == ("your draft", "Draft 1", ["data:image/png;base64,cG5n"])
    assert draft.detail == {"draft": 1, "title": "Sine", "script": "fig", "imageAsset": "sandbox/assets/png"}
    assert shown.detail == {"title": "Sine", "script": "fig", "figureAsset": "sandbox/assets/f", "isUnseen": False}
    assert files.stored == [FIGURE]


@pytest.mark.parametrize(
    ("calls", "is_failing", "asked"),
    [
        ([{"script": "a"}, {"script": "b"}], False, [2]),
        ([{"script": "a"}, {"script": "b"}, {"draft": 1}], False, []),
        ([{"script": "a"}], True, [1]),
    ],
)
async def test_only_a_turn_that_showed_no_plot_gets_its_latest_draft(
    server: ToolServer, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]], *, is_failing: bool, asked: list[int]
) -> None:
    numbers = iter(range(1, 9))
    after_answer: list[int] = []
    has_answered = False

    def respond(message: dict[str, Any]) -> dict[str, Any]:
        if message["method"] == "tools/list":
            return {"tools": []}
        arguments = message["params"]["arguments"]
        if "script" in arguments:
            return drafted(next(numbers))
        if has_answered:
            after_answer.append(arguments["draft"])
            if is_failing:
                raise RuntimeError("the tool server is gone")
        return SHOWN

    async def turn(*, run: Any, **_: Any) -> Any:
        nonlocal has_answered
        for arguments in calls:
            await run(ToolCall("p", "show_plot", arguments), lambda _label: None)
        has_answered = True
        yield ("token", "As the plot shows")

    server.respond = respond
    monkeypatch.setattr(chat_tools, "stream_tool_turn", turn)
    events = [event async for event in chat_tools.stream_chat_with_tools(chat(), enabled=["show_plot"])]

    assert after_answer == asked
    is_shown = bool(asked) and not is_failing
    assert [name for name, _ in events] == ["token", *(["tool_call", "tool_result"] if is_shown else [])]
    if is_shown:
        assert events[1][1]["id"] == events[2][1]["id"] != "p"


@pytest.mark.parametrize("sees_images", [True, False])
async def test_the_note_on_a_draft_reaches_the_model_only(server: ToolServer, *, sees_images: bool) -> None:
    server.result = drafted(1)
    server.result["structuredContent"]["note"] = "Check the arrows"
    draft = await call(chat(sees_images=sees_images), "show_plot", script="fig")
    assert draft.content.endswith("\nCheck the arrows")
    assert "note" not in draft.detail


async def test_only_showing_the_same_draft_again_counts(server: ToolServer) -> None:
    tools = chat()
    server.result = SHOWN
    outcomes = [await call(tools, "show_plot", draft=draft) for draft in (1, 2, "1")]
    assert [outcome.is_counted for outcome in outcomes] == [False, False, True]


async def test_a_plot_that_could_not_be_stored_does_not_count_as_shown(server: ToolServer, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = chat()
    server.result = drafted(1)
    await call(tools, "show_plot", script="fig")
    server.result = SHOWN
    with monkeypatch.context() as broken:
        broken.setattr(tools.files, "store_figure", AsyncMock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            await call(tools, "show_plot", draft=1)
    assert await tools.show_forgotten_plot() is not None


async def test_a_model_without_sight_is_told_so_and_its_plot_is_marked(server: ToolServer) -> None:
    tools = chat(sees_images=False)
    server.result = drafted(3)
    draft = await call(tools, "show_plot", script="fig")
    server.result = SHOWN

    assert draft.images == []
    assert "draft 3" in draft.content and "`draft: 3`" in draft.content
    assert draft.detail["imageAsset"] == "sandbox/assets/png"
    assert (await call(tools, "show_plot", draft=3)).detail["isUnseen"] is True


async def test_a_failed_tool_and_a_refused_message_are_told_apart(server: ToolServer) -> None:
    server.result = {"content": [text("NameError: np")], "isError": True}
    failed = await call(chat(), "show_plot")
    assert (failed.error, failed.content, failed.summary) == ("NameError: np", "NameError: np", "Failed")

    server.error = {"code": -32602, "message": "unknown tool"}
    with pytest.raises(chat_tools.ChatToolError, match="unknown tool"):
        await call(chat(), "terminal")
