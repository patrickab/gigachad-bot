"""Offers tools to a chat model, runs the calls it makes and gives it the results, until it answers."""

# Every generator is read inside `aclosing`, so that ending a turn closes its model stream:
# a bare `async for` leaves a suspended inner generator open until it is garbage collected.

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import aclosing
from dataclasses import asdict, dataclass, field, replace
import json
import re
import time
from typing import Any, TypedDict
from uuid import uuid4

from lib.foundation.llm_json import extract_json_from_llm
from lib.model_access import completions

MAX_TOOL_CALLS = 12
# Without it a model that wanted another call ends its answer empty.
_OUT_OF_CALLS = "No more tool calls are possible in this answer. Answer now with what you have."
# The first line of a fenced block that may hold a tool call written as text. The call's object may open on it.
_CALL_FENCE_LINE = re.compile(r'`+\s*(json|tool_call|tool_code)?\s*(\{\s*(".*)?)?')


class Source(TypedDict):
    label: str
    url: str
    title: str


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    # What the browser shows while the tool runs.
    stage_label: str

    @property
    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolOutcome:
    """What a call gave: `content` and `images` for the model only, the rest for the browser only."""

    content: str
    summary: str = ""
    sources: list[Source] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)
    # Whether the call uses up one of the answer's `MAX_TOOL_CALLS`.
    is_counted: bool = True
    error: str | None = None
    # Data URIs.
    images: list[str] = field(default_factory=list)

    def result_event(self, call: ToolCall) -> dict[str, Any]:
        """The browser's `tool_result` payload."""
        return {
            "id": call.id,
            "name": call.name,
            "summary": self.summary,
            "sources": self.sources,
            "detail": self.detail,
            "error": self.error,
        }

    def message(self, call: ToolCall) -> dict[str, Any]:
        """The model's tool message."""
        content: str | list[dict[str, Any]] = self.content
        if self.images:
            pictures = [{"type": "image_url", "image_url": {"url": image}} for image in self.images]
            # Providers refuse an empty text part
            texts = [{"type": "text", "text": self.content}] if self.content else []
            content = [*texts, *pictures]
        return {"role": "tool", "tool_call_id": call.id, "content": content}


type RunTool = Callable[[ToolCall], Awaitable[ToolOutcome]]


def _progress_event(call: ToolCall, label: str, status: str, started_at: float, duration: float) -> dict[str, Any]:
    """The browser's `tool_progress` payload, whose list of stages holds the one stage of a tool."""
    stage = {"id": "stage-1", "label": label, "status": status, "started_at": started_at, "duration": duration}
    return {"id": call.id, "stages": [stage]}


async def _outcome(run: RunTool, call: ToolCall) -> ToolOutcome:
    """What *call* gave. A failure is an outcome too, so the stream goes on."""
    try:
        return await run(call)
    except Exception as exc:  # noqa: BLE001
        message = str(exc) or exc.__class__.__name__
        return ToolOutcome(content=f"The {call.name} tool failed: {message}", summary="Failed", error=message)


def _accumulate_tool_calls(pending: dict[int, dict[str, Any]], deltas: list[Any]) -> None:
    """Join the streamed fragments of tool calls into *pending*, by call index."""
    for delta in deltas:
        slot = pending.setdefault(delta.index, {"id": "", "name": "", "arguments": ""})
        if delta.id:
            slot["id"] = delta.id
        if delta.function is None:
            continue
        if delta.function.name:
            slot["name"] = delta.function.name
        if delta.function.arguments:
            slot["arguments"] += delta.function.arguments


def _may_be_call(text: str) -> bool:
    """Whether *text*, the beginning of a reply, may still turn out to be a tool call written as text."""
    text = text.lstrip()
    if text.startswith("["):
        # A list of calls opens with an object, a source label or a link does not.
        first = text[1:].lstrip()
        return not first or first.startswith("{")
    if not text.startswith("`"):
        return not text or text.startswith("{")
    first_line, line_end, _ = text.partition("\n")
    return not line_end or _CALL_FENCE_LINE.fullmatch(first_line) is not None


def _tool_call_from_text(text: str, names: set[str]) -> ToolCall | None:
    """The call of one of the tools *names* that *text* spells, as models without native tool calling write it."""
    try:
        payload = extract_json_from_llm(text)
    except ValueError:
        return None
    if isinstance(payload.get("function"), dict):
        payload = payload["function"]
    name = payload.get("name") or payload.get("tool") or payload.get("tool_name")
    if not isinstance(name, str) or name not in names:
        return None
    args = payload.get("arguments")
    if args is None:
        args = payload.get("parameters") or payload.get("args") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    return ToolCall(f"text_{name}_{uuid4().hex[:8]}", name, args if isinstance(args, dict) else {})


def _arguments(raw: str) -> dict[str, Any]:
    try:
        arguments = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return arguments if isinstance(arguments, dict) else {}


@dataclass
class _Round:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    thinking_blocks: list[dict[str, Any]] = field(default_factory=list)

    def message(self) -> dict[str, Any]:
        """The round as the assistant message its tool results follow."""
        message: dict[str, Any] = {
            "role": "assistant",
            "content": self.text or None,
            "tool_calls": [
                {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.arguments)}}
                for call in self.calls
            ],
        }
        # Without its thinking back Anthropic runs the next round without any.
        if self.thinking_blocks:
            message["thinking_blocks"] = self.thinking_blocks
        return message


async def _run_round(
    *, model: str, messages: list[dict[str, Any]], tools: Sequence[Tool], usage: dict[str, int], kwargs: dict[str, Any], out: _Round
) -> AsyncGenerator[tuple[str, Any], None]:
    """Stream one completion, yielding `token` events and filling *usage* and *out*."""
    pending: dict[int, dict[str, Any]] = {}
    in_reasoning = False
    # Leading text that may still become a call written as text, not shown yet. None once it cannot.
    held: str | None = "" if tools else None

    specs = [tool.spec for tool in tools] or None
    async with aclosing(completions.stream(model, messages, tools=specs, **kwargs)) as chunks:
        async for chunk in chunks:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                for key in usage:
                    usage[key] = getattr(chunk_usage, key, 0) or 0
                continue
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = choices[0].delta
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                if not in_reasoning:
                    in_reasoning = True
                    yield ("token", "<thought>\n")
                yield ("token", reasoning)
            if delta.content:
                if in_reasoning:
                    in_reasoning = False
                    yield ("token", "\n</thought>")
                out.text += delta.content
                if held is None:
                    yield ("token", delta.content)
                else:
                    held += delta.content
                    if not _may_be_call(held):
                        yield ("token", held)
                        held = None
            if delta.tool_calls:
                _accumulate_tool_calls(pending, delta.tool_calls)
            # The gateway sends each block whole and signed.
            out.thinking_blocks.extend(getattr(delta, "thinking_blocks", None) or [])

    if in_reasoning:
        yield ("token", "\n</thought>")

    out.calls = [
        ToolCall(call["id"] or f"call_{uuid4().hex[:8]}", call["name"], _arguments(call["arguments"]))
        for _, call in sorted(pending.items())
        if call["name"]
    ]
    if held and not out.calls and (written := _tool_call_from_text(held, {tool.name for tool in tools})):
        out.calls = [written]
        out.text = ""
    elif held:
        yield ("token", held)


async def stream_tool_turn(
    *,
    model: str,
    user_msg: str,
    history: list[dict[str, Any]],
    system_prompt: str,
    img: completions.ImageInput | list[completions.ImageInput] | tuple[completions.ImageInput, ...] | None = None,
    tools: Sequence[Tool],
    run: RunTool,
    guidance: str,
    **kwargs: Any,  # noqa: ANN401 - completion options pass through to the provider
) -> AsyncGenerator[tuple[str, Any], None]:
    """Stream the events of a turn: the model's text, its calls of *tools* run by *run*, and at last the token usage.

    After `MAX_TOOL_CALLS` counted calls no tools are offered any more, so the turn always ends in text.
    """
    prompt = "\n\n".join(filter(None, [system_prompt, guidance])) if tools else system_prompt
    messages = completions.build_messages(user_msg, history, prompt, img)
    stage_labels = {tool.name: tool.stage_label for tool in tools}
    # The last round's, not the sum: each round sends the whole history again, and the chat shows how full the context is.
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    calls_left = MAX_TOOL_CALLS if tools else 0
    has_text = False

    while True:
        current = _Round()
        round_events = _run_round(
            model=model, messages=messages, tools=tools if calls_left else (), usage=usage, kwargs=kwargs, out=current
        )
        is_first_token = True
        async with aclosing(round_events) as events:
            async for event in events:
                if is_first_token and has_text:
                    yield ("token", "\n\n")
                is_first_token = False
                yield event
        has_text = has_text or not is_first_token
        if not current.calls or not calls_left:
            break

        messages.append(current.message())
        for call in current.calls:
            yield ("tool_call", asdict(call))
            if call.name not in stage_labels:
                refusal = f"Tool `{call.name}` was not enabled for this turn."
                outcome = ToolOutcome(content=refusal, summary="Not enabled", error=refusal)
            elif not calls_left:
                refusal = f"The limit of {MAX_TOOL_CALLS} tool calls per answer is reached."
                outcome = ToolOutcome(content=refusal, summary="Limit reached", error=refusal)
            else:
                label = stage_labels[call.name]
                started_at = time.time()
                yield ("tool_progress", _progress_event(call, label, "running", started_at, 0.0))
                outcome = await _outcome(run, call)
                status = "error" if outcome.error else "done"
                yield ("tool_progress", _progress_event(call, label, status, started_at, time.time() - started_at))
            # A refused call counts too, else a model that keeps naming an unknown tool would never end.
            if outcome.is_counted:
                calls_left = max(0, calls_left - 1)
            yield ("tool_result", outcome.result_event(call))
            if not calls_left:
                outcome = replace(outcome, content=f"{outcome.content}\n\n{_OUT_OF_CALLS}")
            messages.append(outcome.message(call))

    if any(usage.values()):
        yield ("usage", usage)
