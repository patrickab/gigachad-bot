# `src/lib/tools.py`

Bind Gigachad's built-in tools to the generic one-call runtime.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/completions.py`](completions.py.md)
- [`src/lib/prompts/non_user_prompts.py`](prompts/non_user_prompts.py.md)
- [`src/lib/research.py`](research.py.md)
- [`src/lib/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)
- [`src/lib/tool_context.py`](tool_context.py.md)
- [`src/lib/toolcalling.py`](toolcalling.py.md)
- [`src/lib/web_search.py`](web_search.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stream_chat_with_tools`](#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream one optional tool call and the answer, each call bound to *context* with its id. | `src/lib/tools.py:230-250` |
| [`BUILTIN_TOOLS`](#interface-BUILTIN_TOOLS) | constant | ×0 | ×0 |  | `src/lib/tools.py:167-227` |
| [`TOOL_GUIDANCE`](#interface-TOOL_GUIDANCE) | constant | ×0 | ×0 |  | `src/lib/tools.py:23-27` |

<a id="interface-stream_chat_with_tools"></a>

**`stream_chat_with_tools`** · `src/lib/tools.py:230-250` · function · ×1 files · ×1 uses

```python
async def stream_chat_with_tools(
    context: ToolContext,
    *,
    system_prompt: str,
    enabled: list[str],
    **kwargs: Any,  # noqa: ANN401 - completion options pass through to the provider
) -> AsyncIterator[tuple[str, Any]]
```

Stream one optional tool call and the answer, each call bound to *context* with its id.

<a id="interface-BUILTIN_TOOLS"></a>

**`BUILTIN_TOOLS`** · `src/lib/tools.py:167-227` · constant · ×0 files · ×0 uses

```python
BUILTIN_TOOLS: ToolCatalog[ToolContext]
```

<a id="interface-TOOL_GUIDANCE"></a>

**`TOOL_GUIDANCE`** · `src/lib/tools.py:23-27` · constant · ×0 files · ×0 uses

```python
TOOL_GUIDANCE
```
