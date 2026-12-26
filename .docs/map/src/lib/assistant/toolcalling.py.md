# `src/lib/assistant/toolcalling.py`

Runs a chat turn in which the model may call at most one tool and then answers with its result.

This is the generic part of tool use in chats and knows no concrete tool. It offers the allowed tools to the model, streams the reply, runs the call the model makes while reporting progress, and asks the model once more for the answer. Models without native tool calling are covered too: a call written as JSON text is recognised.

Consumes:
- Streamed completions from `lib.model_access.completions`, with text, reasoning, tool call and usage parts
- A catalog of tools, each with a JSON schema for its arguments and an async handler

Provides:
- A stream of `token`, `tool_call`, `tool_progress`, `tool_result` and `usage` events for the browser
- Tool failures as a result the model can read, so the stream goes on
- A tool result for the browser without the model-only content and source evidence
- Closing or cancelling a turn closes its model stream and cancels its running tool

Invariants:
- At most one call runs per turn: the first named one, and the answer round offers no tools
- A tool runs only when it was offered in this turn; being registered is not enough
- Signed thinking blocks go back unchanged with the tool result, else the turn after the call runs without thinking; unsigned ones are left out because they would be rejected
- The generators are read inside `aclosing`, else a stopped turn ends its model stream and tool only at garbage collection

Facts:
- A cancelled tool is not waited for; a blocking call it made in a thread still runs to its end
- Reply text that opens with `{`, `[` or a backtick is held back until the round ends when tools are offered, as it could be a call in text form
- Held text is dropped when the model also made a native call
- A stream chunk carrying usage is read for usage only; any content in it is ignored
- Reasoning is streamed inside `<thought>` tags as ordinary tokens; each round, and reasoning that resumes after text, opens a new block, so an answer can hold several
- The turn's usage is the sum of both rounds, each of which counts the whole prompt, so it exceeds what is in the context
- The finish reason is not read: an answer cut by the token limit ends like a complete one
- Arguments that are not valid JSON become an empty object, so a tool with required arguments rejects the call
- The schema check covers only required, unknown, string type and maximum length; other schema rules are not enforced
- A tool marked as not answering ends the turn with its result

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/foundation/llm_json.py`](../foundation/llm_json.py.md)
- [`src/lib/model_access/completions.py`](../model_access/completions.py.md)

## Imported by

- [`src/lib/assistant/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/assistant/tools.py`](tools.py.md)
- [`src/lib/assistant/web_search.py`](web_search.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolOutcome`](#interface-ToolOutcome) | class | ×2 | ×19 | Keep model-visible content separate from browser-only metadata. | `src/lib/assistant/toolcalling.py:53-73` |
| [`Source`](#interface-Source) | class | ×1 | ×4 | One cited web source; `content` is the evidence text the model sees, never the browser. | `src/lib/assistant/toolcalling.py:34-40` |
| [`Stage`](#interface-Stage) | unknown | ×1 | ×7 |  | `src/lib/assistant/toolcalling.py` |
| [`ToolCatalog`](#interface-ToolCatalog) | class | ×1 | ×2 | Offer and execute a closed set of tool definitions. | `src/lib/assistant/toolcalling.py:162-231` |
| [`ToolDefinition`](#interface-ToolDefinition) | class | ×1 | ×7 |  | `src/lib/assistant/toolcalling.py:122-135` |
| [`sandbox_unavailable`](#interface-sandbox_unavailable) | function | ×1 | ×2 | Report that a sandbox-backed tool has no sandbox service configured. | `src/lib/assistant/toolcalling.py:76-78` |
| [`stream_tool_turn`](#interface-stream_tool_turn) | function | ×1 | ×1 | Offer tools once, dispatch at most one call, then force an answer. | `src/lib/assistant/toolcalling.py:371-434` |
| [`StageTimeline`](#interface-StageTimeline) | class | ×0 | ×0 | Record a tool's stages, closing the running one whenever the next begins or the tool ends. | `src/lib/assistant/toolcalling.py:88-114` |
| [`ToolCall`](#interface-ToolCall) | class | ×0 | ×0 | One tool call requested by the model, native or recovered from text. | `src/lib/assistant/toolcalling.py:44-49` |
| [`ToolProgress`](#interface-ToolProgress) | class | ×0 | ×0 | A snapshot of a tool's stage timeline, safe to send over SSE. | `src/lib/assistant/toolcalling.py:82-85` |

<a id="interface-ToolOutcome"></a>

**`ToolOutcome`** · `src/lib/assistant/toolcalling.py:53-73` · class · ×2 files · ×19 uses

```python
class ToolOutcome
```

Keep model-visible content separate from browser-only metadata.

<a id="interface-Source"></a>

**`Source`** · `src/lib/assistant/toolcalling.py:34-40` · class · ×1 files · ×4 uses

```python
class Source(TypedDict)
```

One cited web source; `content` is the evidence text the model sees, never the browser.

<a id="interface-Stage"></a>

**`Stage`** · `src/lib/assistant/toolcalling.py` · unknown · ×1 files · ×7 uses

<a id="interface-ToolCatalog"></a>

**`ToolCatalog`** · `src/lib/assistant/toolcalling.py:162-231` · class · ×1 files · ×2 uses

```python
class ToolCatalog[ContextT]
```

Offer and execute a closed set of tool definitions.

<a id="interface-ToolDefinition"></a>

**`ToolDefinition`** · `src/lib/assistant/toolcalling.py:122-135` · class · ×1 files · ×7 uses

```python
class ToolDefinition[ContextT]
```

<a id="interface-sandbox_unavailable"></a>

**`sandbox_unavailable`** · `src/lib/assistant/toolcalling.py:76-78` · function · ×1 files · ×2 uses

```python
def sandbox_unavailable(tool: str) -> ToolOutcome
```

Report that a sandbox-backed tool has no sandbox service configured.

<a id="interface-stream_tool_turn"></a>

**`stream_tool_turn`** · `src/lib/assistant/toolcalling.py:371-434` · function · ×1 files · ×1 uses

```python
async def stream_tool_turn[ContextT](
    *,
    model: str,
    user_msg: str,
    history: list[dict[str, Any]],
    system_prompt: str,
    img: completions.ImageInput | list[completions.ImageInput] | tuple[completions.ImageInput, ...] | None = None,
    enabled: list[str],
    catalog: ToolCatalog[ContextT],
    context_for_call: Callable[[str], ContextT],
    guidance: str,
    **kwargs: Any,  # noqa: ANN401 - completion options pass through to the provider
) -> AsyncGenerator[tuple[str, Any], None]
```

Offer tools once, dispatch at most one call, then force an answer.

<a id="interface-StageTimeline"></a>

**`StageTimeline`** · `src/lib/assistant/toolcalling.py:88-114` · class · ×0 files · ×0 uses

```python
class StageTimeline
```

Record a tool's stages, closing the running one whenever the next begins or the tool ends.

<a id="interface-ToolCall"></a>

**`ToolCall`** · `src/lib/assistant/toolcalling.py:44-49` · class · ×0 files · ×0 uses

```python
class ToolCall
```

One tool call requested by the model, native or recovered from text.

<a id="interface-ToolProgress"></a>

**`ToolProgress`** · `src/lib/assistant/toolcalling.py:82-85` · class · ×0 files · ×0 uses

```python
class ToolProgress
```

A snapshot of a tool's stage timeline, safe to send over SSE.
