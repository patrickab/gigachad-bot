# `src/lib/tools.py`

Bind Gigachad's built-in tools to the generic one-call runtime.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/completions.py`](completions.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/learnharness.py`](learnharness.py.md)
- [`src/lib/prompts/non_user_prompts.py`](prompts/non_user_prompts.py.md)
- [`src/lib/research.py`](research.py.md)
- [`src/lib/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)
- [`src/lib/tool_context.py`](tool_context.py.md)
- [`src/lib/toolcalling.py`](toolcalling.py.md)
- [`src/lib/upstream.py`](upstream.py.md)
- [`src/lib/web_search.py`](web_search.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`stream_chat_with_tools`](#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream one optional tool call and the answer, each call bound to *context* with its id. | `src/lib/tools.py:292-316` |
| [`BUILTIN_TOOLS`](#interface-BUILTIN_TOOLS) | constant | ×0 | ×0 |  | `src/lib/tools.py:212-284` |
| [`HOST_TOOLS`](#interface-HOST_TOOLS) | constant | ×0 | ×0 |  | `src/lib/tools.py:32` |
| [`TOOL_GUIDANCE`](#interface-TOOL_GUIDANCE) | constant | ×0 | ×0 |  | `src/lib/tools.py:25-29` |
| [`offered_tools`](#interface-offered_tools) | function | ×0 | ×0 | The tools of *enabled* this login may be offered: `HOST_TOOLS` only with the host capability. | `src/lib/tools.py:287-289` |

<a id="interface-stream_chat_with_tools"></a>

**`stream_chat_with_tools`** · `src/lib/tools.py:292-316` · function · ×1 files · ×1 uses

```python
async def stream_chat_with_tools(
    context: ToolContext,
    *,
    system_prompt: str,
    enabled: list[str],
    host_access: bool = False,
    **kwargs: Any,  # noqa: ANN401 - completion options pass through to the provider
) -> AsyncIterator[tuple[str, Any]]
```

Stream one optional tool call and the answer, each call bound to *context* with its id.

*host_access*: the login holds the host capability, without it `HOST_TOOLS` are never offered.

<a id="interface-BUILTIN_TOOLS"></a>

**`BUILTIN_TOOLS`** · `src/lib/tools.py:212-284` · constant · ×0 files · ×0 uses

```python
BUILTIN_TOOLS: ToolCatalog[ToolContext]
```

<a id="interface-HOST_TOOLS"></a>

**`HOST_TOOLS`** · `src/lib/tools.py:32` · constant · ×0 files · ×0 uses

```python
HOST_TOOLS
```

<a id="interface-TOOL_GUIDANCE"></a>

**`TOOL_GUIDANCE`** · `src/lib/tools.py:25-29` · constant · ×0 files · ×0 uses

```python
TOOL_GUIDANCE
```

<a id="interface-offered_tools"></a>

**`offered_tools`** · `src/lib/tools.py:287-289` · function · ×0 files · ×0 uses

```python
def offered_tools(enabled: list[str], *, host_access: bool) -> list[str]
```

The tools of *enabled* this login may be offered: `HOST_TOOLS` only with the host capability.
