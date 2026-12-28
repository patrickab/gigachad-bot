# `src/lib/assistant/toolcalling.py`

Runs a chat turn in which the model may call tools, gets their results and finally answers in text.

This is the generic part of tool use in chats and knows no concrete tool. It offers the tools, streams each round's reply, runs the calls the model makes while reporting progress, and asks again until a round calls nothing. Models without native tool calling are covered too: a call written as JSON text is recognised.

Consumes:
- Streamed completions with text, reasoning, tool call, thinking block and usage parts
- From the caller: tools with a JSON schema each, and the function that runs a call

Provides:
- A stream of `token`, `tool_call`, `tool_progress`, `tool_result` and `usage` events
- Tool failures as a result the model can read, so the stream goes on
- A tool result for the browser without the model-only content

Invariants:
- An answer runs at most `MAX_TOOL_CALLS` counted calls; the round after the last offers no tools
- A call to a tool not offered in this turn is answered with a refusal, not run
- Signed thinking blocks go back with the tool results; unsigned ones are left out
- The generators are read inside `aclosing`

Facts:
- A call written as text is looked for only when tools are offered and the round made no native call; reply text that opens like such a call is held back until the round ends
- Arguments that are not a JSON object become an empty one, and this module does not check them against the tool's schema

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/foundation/llm_json.py`](../foundation/llm_json.py.md)
- [`src/lib/model_access/completions.py`](../model_access/completions.py.md)

## Imported by

- [`src/lib/assistant/chat_tools.py`](chat_tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Source`](#interface-Source) | class | ×1 | ×1 |  | `src/lib/assistant/toolcalling.py:30-33` |
| [`Stage`](#interface-Stage) | unknown | ×1 | ×1 |  | `src/lib/assistant/toolcalling.py` |
| [`Tool`](#interface-Tool) | class | ×1 | ×3 |  | `src/lib/assistant/toolcalling.py:37-47` |
| [`ToolCall`](#interface-ToolCall) | class | ×1 | ×3 |  | `src/lib/assistant/toolcalling.py:51-54` |
| [`ToolOutcome`](#interface-ToolOutcome) | class | ×1 | ×11 | What a call gave: `content` and `images` for the model only, the rest for the browser only. | `src/lib/assistant/toolcalling.py:58-90` |
| [`stream_tool_turn`](#interface-stream_tool_turn) | function | ×1 | ×1 | Stream the events of a turn: the model's text, its calls of *tools* run by *run*, and at last the token usage. | `src/lib/assistant/toolcalling.py:312-377` |
| [`MAX_TOOL_CALLS`](#interface-MAX_TOOL_CALLS) | constant | ×0 | ×0 |  | `src/lib/assistant/toolcalling.py:20` |
| [`StageTimeline`](#interface-StageTimeline) | class | ×0 | ×0 | The stages of a running tool, one after the other, with their durations. | `src/lib/assistant/toolcalling.py:101-125` |
| [`ToolProgress`](#interface-ToolProgress) | class | ×0 | ×0 |  | `src/lib/assistant/toolcalling.py:97-98` |

<a id="interface-Source"></a>

**`Source`** · `src/lib/assistant/toolcalling.py:30-33` · class · ×1 files · ×1 uses

```python
class Source(TypedDict)
```

<a id="interface-Stage"></a>

**`Stage`** · `src/lib/assistant/toolcalling.py` · unknown · ×1 files · ×1 uses

<a id="interface-Tool"></a>

**`Tool`** · `src/lib/assistant/toolcalling.py:37-47` · class · ×1 files · ×3 uses

```python
class Tool
```

<a id="interface-ToolCall"></a>

**`ToolCall`** · `src/lib/assistant/toolcalling.py:51-54` · class · ×1 files · ×3 uses

```python
class ToolCall
```

<a id="interface-ToolOutcome"></a>

**`ToolOutcome`** · `src/lib/assistant/toolcalling.py:58-90` · class · ×1 files · ×11 uses

```python
class ToolOutcome
```

What a call gave: `content` and `images` for the model only, the rest for the browser only.

<a id="interface-stream_tool_turn"></a>

**`stream_tool_turn`** · `src/lib/assistant/toolcalling.py:312-377` · function · ×1 files · ×1 uses

```python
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
) -> AsyncGenerator[tuple[str, Any], None]
```

Stream the events of a turn: the model's text, its calls of *tools* run by *run*, and at last the token usage.

After `MAX_TOOL_CALLS` counted calls no tools are offered any more, so the turn always ends in text.

<a id="interface-MAX_TOOL_CALLS"></a>

**`MAX_TOOL_CALLS`** · `src/lib/assistant/toolcalling.py:20` · constant · ×0 files · ×0 uses

```python
MAX_TOOL_CALLS
```

<a id="interface-StageTimeline"></a>

**`StageTimeline`** · `src/lib/assistant/toolcalling.py:101-125` · class · ×0 files · ×0 uses

```python
class StageTimeline
```

The stages of a running tool, one after the other, with their durations.

<a id="interface-ToolProgress"></a>

**`ToolProgress`** · `src/lib/assistant/toolcalling.py:97-98` · class · ×0 files · ×0 uses

```python
class ToolProgress
```
