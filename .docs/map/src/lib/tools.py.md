# `src/lib/tools.py`

Defines the chat's built-in tools: web search, deep research, charts, diagrams, mind maps, OCR, workspace agent.

Holds what the model is told about each tool and the code that carries out a call. Chats use it to stream a reply in which the model may use one of these tools; the turn itself is run by the generic tool runtime in `lib.toolcalling`.

Consumes:
- Brave web search and the deep research agent, for sources and reports
- The sandbox service, for charts and the workspace agent
- The whole conversation, sent to the chat's model again for diagrams and mind maps

Provides:
- The closed set of built-in tools a chat can enable by name
- A streamed chat reply with at most one tool call

Invariants:
- Tools without arguments, except OCR, take the request from the conversation in the context, so the caller must fill in history and message

Facts:
- The tool descriptions, parameter descriptions and guidance text are prompts: rewording them changes when and how a model calls a tool
- Web search runs no model of its own: the query's quality and depth come from the calling model; depth is medium when left out
- The web search query is cut to 600 characters before the search domain is put in front
- The search domain setting is a keyword put before the query, not a filter
- The mind map is the whole reply, so no answer round follows it
- The diagram result tells the model the user already sees the diagram, else it would repeat it
- Deep research sources carry only a URL and label, without title or evidence text
- Without a sandbox service the chart and workspace tools answer that they are not configured
- OCR uses the vision model, else the chat's model, and needs an attached image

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
| [`stream_chat_with_tools`](#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream one optional tool call and the answer, each call bound to *context* with its id. | `src/lib/tools.py:251-270` |
| [`BUILTIN_TOOLS`](#interface-BUILTIN_TOOLS) | constant | ×0 | ×0 |  | `src/lib/tools.py:188-248` |
| [`TOOL_GUIDANCE`](#interface-TOOL_GUIDANCE) | constant | ×0 | ×0 |  | `src/lib/tools.py:23-27` |

<a id="interface-stream_chat_with_tools"></a>

**`stream_chat_with_tools`** · `src/lib/tools.py:251-270` · function · ×1 files · ×1 uses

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

**`BUILTIN_TOOLS`** · `src/lib/tools.py:188-248` · constant · ×0 files · ×0 uses

```python
BUILTIN_TOOLS: ToolCatalog[ToolContext]
```

<a id="interface-TOOL_GUIDANCE"></a>

**`TOOL_GUIDANCE`** · `src/lib/tools.py:23-27` · constant · ×0 files · ×0 uses

```python
TOOL_GUIDANCE
```
