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
| [`Source`](#interface-Source) | class | ×1 | ×1 | One cited web source. | `src/lib/assistant/toolcalling.py:33-38` |
| [`Stage`](#interface-Stage) | unknown | ×1 | ×1 |  | `src/lib/assistant/toolcalling.py` |
| [`Tool`](#interface-Tool) | class | ×1 | ×3 | A tool as the model is offered it. | `src/lib/assistant/toolcalling.py:42-54` |
| [`ToolCall`](#interface-ToolCall) | class | ×1 | ×3 | One tool call requested by the model, native or recovered from text. | `src/lib/assistant/toolcalling.py:58-63` |
| [`ToolOutcome`](#interface-ToolOutcome) | class | ×1 | ×11 | Keep model-visible content separate from browser-only metadata. | `src/lib/assistant/toolcalling.py:67-99` |
| [`stream_tool_turn`](#interface-stream_tool_turn) | function | ×1 | ×1 | Stream rounds of the model and the calls it makes, up to the round that calls nothing. | `src/lib/assistant/toolcalling.py:330-392` |
| [`MAX_TOOL_CALLS`](#interface-MAX_TOOL_CALLS) | constant | ×0 | ×0 |  | `src/lib/assistant/toolcalling.py:24` |
| [`StageTimeline`](#interface-StageTimeline) | class | ×0 | ×0 | Record a tool's stages, closing the running one whenever the next begins or the tool ends. | `src/lib/assistant/toolcalling.py:112-138` |
| [`ToolProgress`](#interface-ToolProgress) | class | ×0 | ×0 | A snapshot of a tool's stage timeline, safe to send over SSE. | `src/lib/assistant/toolcalling.py:106-109` |

<a id="interface-Source"></a>

**`Source`** · `src/lib/assistant/toolcalling.py:33-38` · class · ×1 files · ×1 uses

```python
class Source(TypedDict)
```

One cited web source.

<a id="interface-Stage"></a>

**`Stage`** · `src/lib/assistant/toolcalling.py` · unknown · ×1 files · ×1 uses

<a id="interface-Tool"></a>

**`Tool`** · `src/lib/assistant/toolcalling.py:42-54` · class · ×1 files · ×3 uses

```python
class Tool
```

A tool as the model is offered it.

<a id="interface-ToolCall"></a>

**`ToolCall`** · `src/lib/assistant/toolcalling.py:58-63` · class · ×1 files · ×3 uses

```python
class ToolCall
```

One tool call requested by the model, native or recovered from text.

<a id="interface-ToolOutcome"></a>

**`ToolOutcome`** · `src/lib/assistant/toolcalling.py:67-99` · class · ×1 files · ×11 uses

```python
class ToolOutcome
```

Keep model-visible content separate from browser-only metadata.

<a id="interface-stream_tool_turn"></a>

**`stream_tool_turn`** · `src/lib/assistant/toolcalling.py:330-392` · function · ×1 files · ×1 uses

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

Stream rounds of the model and the calls it makes, up to the round that calls nothing.

<a id="interface-MAX_TOOL_CALLS"></a>

**`MAX_TOOL_CALLS`** · `src/lib/assistant/toolcalling.py:24` · constant · ×0 files · ×0 uses

```python
MAX_TOOL_CALLS
```

<a id="interface-StageTimeline"></a>

**`StageTimeline`** · `src/lib/assistant/toolcalling.py:112-138` · class · ×0 files · ×0 uses

```python
class StageTimeline
```

Record a tool's stages, closing the running one whenever the next begins or the tool ends.

<a id="interface-ToolProgress"></a>

**`ToolProgress`** · `src/lib/assistant/toolcalling.py:106-109` · class · ×0 files · ×0 uses

```python
class ToolProgress
```

A snapshot of a tool's stage timeline, safe to send over SSE.
