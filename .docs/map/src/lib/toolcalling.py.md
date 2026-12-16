# `src/lib/toolcalling.py`

Offer, parse, dispatch, and answer with at most one tool call per turn.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/async_utils.py`](async_utils.py.md)
- [`src/lib/completions.py`](completions.py.md)
- [`src/lib/llm_json.py`](llm_json.py.md)

## Imported by

- [`src/lib/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/tools.py`](tools.py.md)
- [`src/lib/web_search.py`](web_search.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolOutcome`](#interface-ToolOutcome) | class | ×2 | ×32 | Keep model-visible content separate from browser-only metadata. | `src/lib/toolcalling.py:49-69` |
| [`Source`](#interface-Source) | class | ×1 | ×4 | One cited web source; `content` is the evidence text the model sees, never the browser. | `src/lib/toolcalling.py:30-36` |
| [`Stage`](#interface-Stage) | unknown | ×1 | ×11 |  | `src/lib/toolcalling.py` |
| [`ToolCatalog`](#interface-ToolCatalog) | class | ×1 | ×2 | Offer and execute a closed set of tool definitions. | `src/lib/toolcalling.py:158-224` |
| [`ToolDefinition`](#interface-ToolDefinition) | class | ×1 | ×11 |  | `src/lib/toolcalling.py:118-131` |
| [`sandbox_unavailable`](#interface-sandbox_unavailable) | function | ×1 | ×2 | Report that a sandbox-backed tool has no sandbox service configured. | `src/lib/toolcalling.py:72-74` |
| [`stream_tool_turn`](#interface-stream_tool_turn) | function | ×1 | ×1 | Offer tools once, dispatch at most one call, then force an answer. | `src/lib/toolcalling.py:364-434` |
| [`StageTimeline`](#interface-StageTimeline) | class | ×0 | ×0 | Record a tool's stages, closing the running one whenever the next begins or the tool ends. | `src/lib/toolcalling.py:84-110` |
| [`ToolCall`](#interface-ToolCall) | class | ×0 | ×0 | One tool call requested by the model, native or recovered from text. | `src/lib/toolcalling.py:40-45` |
| [`ToolProgress`](#interface-ToolProgress) | class | ×0 | ×0 | A snapshot of a tool's stage timeline, safe to send over SSE. | `src/lib/toolcalling.py:78-81` |

<a id="interface-ToolOutcome"></a>

**`ToolOutcome`** · `src/lib/toolcalling.py:49-69` · class · ×2 files · ×32 uses

```python
class ToolOutcome
```

Keep model-visible content separate from browser-only metadata.

<a id="interface-Source"></a>

**`Source`** · `src/lib/toolcalling.py:30-36` · class · ×1 files · ×4 uses

```python
class Source(TypedDict)
```

One cited web source; `content` is the evidence text the model sees, never the browser.

<a id="interface-Stage"></a>

**`Stage`** · `src/lib/toolcalling.py` · unknown · ×1 files · ×11 uses

<a id="interface-ToolCatalog"></a>

**`ToolCatalog`** · `src/lib/toolcalling.py:158-224` · class · ×1 files · ×2 uses

```python
class ToolCatalog[ContextT]
```

Offer and execute a closed set of tool definitions.

<a id="interface-ToolDefinition"></a>

**`ToolDefinition`** · `src/lib/toolcalling.py:118-131` · class · ×1 files · ×11 uses

```python
class ToolDefinition[ContextT]
```

<a id="interface-sandbox_unavailable"></a>

**`sandbox_unavailable`** · `src/lib/toolcalling.py:72-74` · function · ×1 files · ×2 uses

```python
def sandbox_unavailable(tool: str) -> ToolOutcome
```

Report that a sandbox-backed tool has no sandbox service configured.

<a id="interface-stream_tool_turn"></a>

**`stream_tool_turn`** · `src/lib/toolcalling.py:364-434` · function · ×1 files · ×1 uses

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
) -> AsyncIterator[tuple[str, Any]]
```

Offer tools once, dispatch at most one call, then force an answer.

<a id="interface-StageTimeline"></a>

**`StageTimeline`** · `src/lib/toolcalling.py:84-110` · class · ×0 files · ×0 uses

```python
class StageTimeline
```

Record a tool's stages, closing the running one whenever the next begins or the tool ends.

<a id="interface-ToolCall"></a>

**`ToolCall`** · `src/lib/toolcalling.py:40-45` · class · ×0 files · ×0 uses

```python
class ToolCall
```

One tool call requested by the model, native or recovered from text.

<a id="interface-ToolProgress"></a>

**`ToolProgress`** · `src/lib/toolcalling.py:78-81` · class · ×0 files · ×0 uses

```python
class ToolProgress
```

A snapshot of a tool's stage timeline, safe to send over SSE.
