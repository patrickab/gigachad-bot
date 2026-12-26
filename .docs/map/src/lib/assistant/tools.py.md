# `src/lib/assistant/tools.py`

Bind Gigachad's built-in tools to the generic one-call runtime.

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/non_user_prompts.py`](non_user_prompts.py.md)
- [`src/lib/assistant/research.py`](research.py.md)
- [`src/lib/assistant/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/assistant/sandbox_service.py`](sandbox_service.py.md)
- [`src/lib/assistant/tool_context.py`](tool_context.py.md)
- [`src/lib/assistant/toolcalling.py`](toolcalling.py.md)
- [`src/lib/assistant/web_search.py`](web_search.py.md)
- [`src/lib/model_access/completions.py`](../model_access/completions.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stream_chat_with_tools`](#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream one optional tool call and the answer, each call bound to *context* with its id. | `src/lib/assistant/tools.py:251-270` |
| [`BUILTIN_TOOLS`](#interface-BUILTIN_TOOLS) | constant | ×0 | ×0 |  | `src/lib/assistant/tools.py:188-248` |
| [`TOOL_GUIDANCE`](#interface-TOOL_GUIDANCE) | constant | ×0 | ×0 |  | `src/lib/assistant/tools.py:23-27` |

<a id="interface-stream_chat_with_tools"></a>

**`stream_chat_with_tools`** · `src/lib/assistant/tools.py:251-270` · function · ×1 files · ×1 uses

```python
def stream_chat_with_tools(
    context: ToolContext,
    *,
    system_prompt: str,
    enabled: list[str],
    **kwargs: Any,  # noqa: ANN401 - completion options pass through to the provider
) -> AsyncGenerator[tuple[str, Any], None]
```

Stream one optional tool call and the answer, each call bound to *context* with its id.

<a id="interface-BUILTIN_TOOLS"></a>

**`BUILTIN_TOOLS`** · `src/lib/assistant/tools.py:188-248` · constant · ×0 files · ×0 uses

```python
BUILTIN_TOOLS: ToolCatalog[ToolContext]
```

<a id="interface-TOOL_GUIDANCE"></a>

**`TOOL_GUIDANCE`** · `src/lib/assistant/tools.py:23-27` · constant · ×0 files · ×0 uses

```python
TOOL_GUIDANCE
```
