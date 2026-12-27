"""The tool loop is the only new chat primitive, so its event order is what gets tested."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from lib.assistant import toolcalling
from lib.assistant.toolcalling import Stage, ToolCall, ToolOutcome
from lib.model_access import completions
from tests.support.assistant import collect_tool_turn, tool, tool_turn
from tests.support.completion_chunks import streamed, text_chunk, tool_chunk, usage_chunk


class Model:
    """Answers each round with the next of *rounds* (the last one again and again) and records what it was sent."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *rounds: list[Any]) -> None:
        self._rounds = list(rounds)
        self.messages: list[list[dict[str, Any]]] = []
        self.offered: list[Any] = []
        monkeypatch.setattr(completions, "stream", self._stream)

    def _stream(self, _model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        self.messages.append(list(messages))
        self.offered.append(kwargs.get("tools"))
        return streamed(self._rounds.pop(0) if len(self._rounds) > 1 else self._rounds[0])


def search(call_id: str = "call_a", index: int = 0) -> SimpleNamespace:
    return tool_chunk(index, call_id, "web_search", '{"query": "x"}')


def names(events: list[tuple[str, Any]]) -> list[str]:
    return [name for name, _ in events]


async def test_tool_free_turn_streams_tokens_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """With tools offered but unused, the turn is an ordinary streamed answer."""
    Model(monkeypatch, [text_chunk("no "), text_chunk("tools"), usage_chunk(7)])

    usage = {"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7}
    assert await collect_tool_turn() == [("token", "no "), ("token", "tools"), ("usage", usage)]


async def test_usage_is_the_last_rounds_since_it_shows_how_full_the_context_is(monkeypatch: pytest.MonkeyPatch) -> None:
    Model(monkeypatch, [search(), usage_chunk(100)], [text_chunk("Answer"), usage_chunk(130)])

    events = await collect_tool_turn()

    assert events[-1] == ("usage", {"prompt_tokens": 130, "completion_tokens": 0, "total_tokens": 130})


@pytest.mark.parametrize("opening", ["[arxiv] says", "[a link](https://example.com)", "[`code`](https://example.com)"])
async def test_an_answer_that_opens_with_a_label_or_a_link_streams(monkeypatch: pytest.MonkeyPatch, opening: str) -> None:
    Model(monkeypatch, [text_chunk("["), text_chunk(opening[1:]), text_chunk(" more")])

    assert await collect_tool_turn() == [("token", opening), ("token", " more")]


async def test_tool_call_keeps_ui_detail_out_of_the_answer_round(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep model content and browser-only metadata on separate projections."""
    model = Model(
        monkeypatch,
        # Arguments arrive fragmented, which is how providers actually stream them.
        [tool_chunk(0, "call_a", "web_search", '{"query": "elect'), tool_chunk(0, "", None, 'ion"}')],
        [text_chunk("Answer [ap]")],
    )
    sources: list[toolcalling.Source] = [{"label": "ap", "url": "u", "title": "AP"}]

    async def run(call: ToolCall, stage: Stage) -> ToolOutcome:
        assert (call.name, call.arguments) == ("web_search", {"query": "election"})
        stage("Searching")
        return ToolOutcome(content="[ap] evidence", summary="1 source", sources=sources, detail={"script": "UI_SCRIPT"})

    events = await collect_tool_turn(run=run)

    assert names(events) == ["tool_call", "tool_progress", "tool_progress", "tool_result", "token"]
    assert events[0][1] == {"id": "call_a", "name": "web_search", "arguments": {"query": "election"}}
    assert [events[index][1]["stages"][0]["status"] for index in (1, 2)] == ["running", "done"]
    result = events[3][1]
    assert (result["summary"], result["detail"], result["sources"]) == ("1 source", {"script": "UI_SCRIPT"}, sources)
    assert "evidence" not in str(result)
    assert events[4] == ("token", "Answer [ap]")

    # Round two must carry the assistant tool_calls turn and its tool result.
    assert [message["role"] for message in model.messages[1]] == ["system", "user", "assistant", "tool"]
    assert model.messages[1][3] == {"role": "tool", "tool_call_id": "call_a", "content": "[ap] evidence"}


async def test_a_result_with_an_image_shows_it_to_the_model_only(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model(monkeypatch, [search()], [text_chunk("done")])

    async def run(_call: ToolCall, _stage: Stage) -> ToolOutcome:
        return ToolOutcome(content="your draft", images=["data:image/png;base64,AAAA"])

    events = await collect_tool_turn(run=run)

    picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    assert model.messages[1][-1]["content"] == [{"type": "text", "text": "your draft"}, picture]
    assert "AAAA" not in str(events)


def _thinking_chunk(reasoning: str, *blocks: dict[str, Any]) -> SimpleNamespace:
    """A streamed gateway chunk: reasoning text next to the signed thinking blocks it belongs to."""
    delta = SimpleNamespace(content=None, tool_calls=None, reasoning_content=reasoning, thinking_blocks=list(blocks))
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)


SIGNED_THINKING_CHUNKS = [
    _thinking_chunk("Let me ", {"type": "thinking", "thinking": "Let me "}),
    _thinking_chunk("search.", {"type": "thinking", "thinking": "search."}),
    _thinking_chunk("", {"type": "thinking", "thinking": "", "signature": "sig-1"}),
    _thinking_chunk("", {"type": "redacted_thinking", "data": "opaque"}),
    _thinking_chunk("unsigned", {"type": "thinking", "thinking": "unsigned"}),
]
SIGNED_BLOCKS = [
    {"type": "thinking", "thinking": "Let me search.", "signature": "sig-1"},
    {"type": "redacted_thinking", "data": "opaque"},
]


@pytest.mark.parametrize(
    ("thinking_chunks", "streamed_text", "sent_back"),
    [
        # Fragments join into signed blocks, unsigned leftovers are dropped
        pytest.param(SIGNED_THINKING_CHUNKS, "Let me ", {"thinking_blocks": SIGNED_BLOCKS}, id="signed"),
        pytest.param([], "Answer", {}, id="no-thinking-sends-no-blocks"),
    ],
)
async def test_signed_thinking_goes_back_with_the_tool_result(
    monkeypatch: pytest.MonkeyPatch,
    thinking_chunks: list[SimpleNamespace],
    streamed_text: str,
    sent_back: dict[str, Any],
) -> None:
    model = Model(monkeypatch, [*thinking_chunks, search()], [text_chunk("Answer")])

    events = await collect_tool_turn()

    assert ("token", streamed_text) in events
    assistant = model.messages[1][2]
    assert assistant["role"] == "assistant"
    assert {name: value for name, value in assistant.items() if name == "thinking_blocks"} == sent_back


async def test_every_call_of_a_round_gets_its_result_and_more_rounds_may_follow(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model(
        monkeypatch,
        [text_chunk("Looking."), search("a", 0), search("b", 1)],
        [search("c")],
        [text_chunk("Answer")],
    )

    events = await collect_tool_turn()

    assert [data["id"] for name, data in events if name == "tool_result"] == ["a", "b", "c"]
    # The text around the calls stays apart
    assert "".join(data for name, data in events if name == "token") == "Looking.\n\nAnswer"
    assistant, first, second = model.messages[1][2:]
    assert [call["id"] for call in assistant["tool_calls"]] == ["a", "b"]
    assert [first["tool_call_id"], second["tool_call_id"]] == ["a", "b"]


async def test_a_model_that_never_stops_calling_is_ended_by_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(toolcalling, "MAX_TOOL_CALLS", 3)
    ran: list[str] = []

    async def run(call: ToolCall, _stage: Stage) -> ToolOutcome:
        ran.append(call.id)
        return ToolOutcome(content="evidence")

    model = Model(monkeypatch, [search("a", 0), search("b", 1)])
    events = await collect_tool_turn(run=run)

    assert len(ran) == 3
    # The call over the limit is answered too, a provider refuses a history with an open call
    results = [data for name, data in events if name == "tool_result"]
    assert [result["error"] for result in results] == [None, None, None, "The limit of 3 tool calls per answer is reached."]
    assert [offer is None for offer in model.offered] == [False, False, True]
    assert "Answer now" in str(model.messages[-1][-1]["content"]) and "Answer now" not in str(model.messages[1])


async def test_calls_that_do_not_count_leave_the_limit_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(toolcalling, "MAX_TOOL_CALLS", 1)
    model = Model(monkeypatch, [search("a")], [search("b")], [search("c")], [text_chunk("Answer")])

    async def run(_call: ToolCall, _stage: Stage) -> ToolOutcome:
        return ToolOutcome(content="draft", is_counted=False)

    events = await collect_tool_turn(run=run)

    assert [data["error"] for name, data in events if name == "tool_result"] == [None, None, None]
    assert all(offer is not None for offer in model.offered)


@pytest.mark.parametrize("fence", ["", "```json\n"])
async def test_tool_call_written_as_plain_text_is_recovered(monkeypatch: pytest.MonkeyPatch, fence: str) -> None:
    """Models without native tool calling (Ollama gemma) emit the call as content.

    That JSON must become a real tool call and must never reach the user as tokens.
    """
    Model(
        monkeypatch,
        [text_chunk(fence + '{"name": "web_search", '), text_chunk('"arguments": {"query": "cheesecake"}}')],
        [text_chunk("Here you go")],
    )

    events = await collect_tool_turn()

    assert names(events) == ["tool_call", "tool_progress", "tool_result", "token"]
    assert events[0][1]["arguments"] == {"query": "cheesecake"}


async def test_held_json_that_is_not_a_tool_call_is_still_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Buffering JSON-looking text must not swallow an answer that genuinely is JSON."""
    Model(monkeypatch, [text_chunk('{"shape": "answer"}')])

    assert await collect_tool_turn() == [("token", '{"shape": "answer"}')]


async def test_an_answer_that_opens_with_a_diagram_streams_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = ["```mermaid\n", "flowchart LR\n", "a --> b\n```"]
    Model(monkeypatch, [text_chunk(chunk) for chunk in chunks])

    assert await collect_tool_turn() == [("token", chunk) for chunk in chunks]


async def test_a_failing_tool_degrades_the_turn_instead_of_the_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom(_call: ToolCall, _stage: Stage) -> ToolOutcome:
        raise RuntimeError("search is down")

    Model(monkeypatch, [search()], [text_chunk("sorry")])
    events = await collect_tool_turn(run=boom)

    (result,) = [data for name, data in events if name == "tool_result"]
    assert (result["error"], result["summary"]) == ("search is down", "Failed")
    assert events[-1] == ("token", "sorry")


async def test_a_tool_the_turn_did_not_enable_is_refused_without_running(monkeypatch: pytest.MonkeyPatch) -> None:
    async def never(_call: ToolCall, _stage: Stage) -> ToolOutcome:
        raise AssertionError("ran")

    Model(monkeypatch, [tool_chunk(0, "call_a", "terminal", "{}")], [text_chunk("cannot do that")])
    events = await collect_tool_turn(run=never)

    (result,) = [data for name, data in events if name == "tool_result"]
    assert result["error"] == "Tool `terminal` was not enabled for this turn."
    assert events[-1] == ("token", "cannot do that")


@pytest.mark.parametrize("stop", ["close", "cancel"])
async def test_stopping_the_turn_cancels_its_running_tool(monkeypatch: pytest.MonkeyPatch, stop: str) -> None:
    cancelled = asyncio.Event()

    async def forever(_call: ToolCall, stage: Stage) -> ToolOutcome:
        stage("Drawing")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError("unreachable")

    Model(monkeypatch, [tool_chunk(0, "call_a", "show_plot", "{}")])
    turn = tool_turn(tools=[tool("show_plot")], run=forever)
    assert [(await anext(turn))[0] for _ in range(2)] == ["tool_call", "tool_progress"]

    if stop == "close":
        await turn.aclose()
    else:
        reader = asyncio.ensure_future(anext(turn))
        await asyncio.sleep(0)  # the reader now waits for the tool's next stage
        reader.cancel()
        await asyncio.wait([reader])

    await asyncio.wait_for(cancelled.wait(), 5)


def test_an_answer_of_images_alone_has_no_empty_text_part() -> None:
    message = ToolOutcome(content="", summary="Done", images=["data:image/png;base64,cG5n"]).message(ToolCall("1", "new_tool", {}))

    assert [part["type"] for part in message["content"]] == ["image_url"]
