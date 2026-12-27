# `src/lib/assistant/chat_tools.py`

Offers the plain chat gigachad's tools for one turn and adds source citations and plot handling.

Consumes:
- genai-host's `POST /tools/chat`, which decides what a chat may call
- The tool loop in toolcalling and the plot files store

Provides:
- A streamed turn with the enabled tools
- A draft plot the model never showed is shown after the answer; a failure there is only logged

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/sandbox_files.py`](sandbox_files.py.md)
- [`src/lib/assistant/toolcalling.py`](toolcalling.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatTools`](#interface-ChatTools) | class | ×1 | ×1 | Runs the calls of one turn. Its labels stay unique across all of the turn's calls. | `src/lib/assistant/chat_tools.py:115-224` |
| [`ToolOptions`](#interface-ToolOptions) | class | ×1 | ×2 | The per-request settings the browser owns. | `src/lib/assistant/chat_tools.py:76-80` |
| [`offered_tools`](#interface-offered_tools) | function | ×1 | ×1 | Every tool of the chat route. | `src/lib/assistant/chat_tools.py:103-106` |
| [`stream_chat_with_tools`](#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream a turn that may call the *enabled* tools. | `src/lib/assistant/chat_tools.py:227-241` |
| [`CITATION_GUIDANCE`](#interface-CITATION_GUIDANCE) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:40-45` |
| [`ChatToolError`](#interface-ChatToolError) | class | ×0 | ×0 | The tool server refused the message itself, not a tool that failed. | `src/lib/assistant/chat_tools.py:83-84` |
| [`TOOL_GUIDANCE`](#interface-TOOL_GUIDANCE) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:35-39` |
| [`UNSEEN_DRAFT`](#interface-UNSEEN_DRAFT) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:46-50` |
| [`list_tools`](#interface-list_tools) | function | ×0 | ×0 | The tools of the chat route among *enabled*; a name it does not offer is no error. | `src/lib/assistant/chat_tools.py:109-111` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:33` |

<a id="interface-ChatTools"></a>

**`ChatTools`** · `src/lib/assistant/chat_tools.py:115-224` · class · ×1 files · ×1 uses

```python
class ChatTools
```

Runs the calls of one turn. Its labels stay unique across all of the turn's calls.

<a id="interface-ToolOptions"></a>

**`ToolOptions`** · `src/lib/assistant/chat_tools.py:76-80` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

The per-request settings the browser owns.

<a id="interface-offered_tools"></a>

**`offered_tools`** · `src/lib/assistant/chat_tools.py:103-106` · function · ×1 files · ×1 uses

```python
async def offered_tools(chat_id: str = "") -> list[Tool]
```

Every tool of the chat route.

<a id="interface-stream_chat_with_tools"></a>

**`stream_chat_with_tools`** · `src/lib/assistant/chat_tools.py:227-241` · function · ×1 files · ×1 uses

```python
async def stream_chat_with_tools(
    tools: ChatTools,
    *,
    enabled: list[str],
    **turn: Any,  # noqa: ANN401 - the turn's fields pass through to the loop
) -> AsyncGenerator[tuple[str, Any], None]
```

Stream a turn that may call the *enabled* tools.

<a id="interface-CITATION_GUIDANCE"></a>

**`CITATION_GUIDANCE`** · `src/lib/assistant/chat_tools.py:40-45` · constant · ×0 files · ×0 uses

```python
CITATION_GUIDANCE
```

<a id="interface-ChatToolError"></a>

**`ChatToolError`** · `src/lib/assistant/chat_tools.py:83-84` · class · ×0 files · ×0 uses

```python
class ChatToolError(RuntimeError)
```

The tool server refused the message itself, not a tool that failed.

<a id="interface-TOOL_GUIDANCE"></a>

**`TOOL_GUIDANCE`** · `src/lib/assistant/chat_tools.py:35-39` · constant · ×0 files · ×0 uses

```python
TOOL_GUIDANCE
```

<a id="interface-UNSEEN_DRAFT"></a>

**`UNSEEN_DRAFT`** · `src/lib/assistant/chat_tools.py:46-50` · constant · ×0 files · ×0 uses

```python
UNSEEN_DRAFT
```

<a id="interface-list_tools"></a>

**`list_tools`** · `src/lib/assistant/chat_tools.py:109-111` · function · ×0 files · ×0 uses

```python
async def list_tools(chat_id: str, enabled: list[str]) -> list[Tool]
```

The tools of the chat route among *enabled*; a name it does not offer is no error.

<a id="interface-logger"></a>

**`logger`** · `src/lib/assistant/chat_tools.py:33` · constant · ×0 files · ×0 uses

```python
logger
```
