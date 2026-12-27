# `src/lib/assistant/chat_tools.py`

Offers the plain chat gigachad's tools for one turn and adds source citations and plot handling.

Consumes:
- genai-host's `POST /tools/chat`, which decides what a chat may call and supplies each tool's description and JSON schema
- The tool loop in toolcalling and the plot files store

Provides:
- A streamed turn with the enabled tools
- Web results labelled for citation; other tools' texts and images passed to the model as they are
- A draft plot the model never showed is shown after the answer; a failure there is only logged

Facts:
- The tool server's answer is one JSON document or one server-sent event; `structuredContent` carries what plots and search sources need
- A plot draft does not count against the call limit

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
| [`ChatTools`](#interface-ChatTools) | class | ×1 | ×1 | Runs the calls of one turn. Its labels stay unique across all of the turn's calls. | `src/lib/assistant/chat_tools.py:121-231` |
| [`ToolOptions`](#interface-ToolOptions) | class | ×1 | ×2 | The per-request settings the browser owns. | `src/lib/assistant/chat_tools.py:78-82` |
| [`offered_tools`](#interface-offered_tools) | function | ×1 | ×1 | Every tool of the chat route for such a login. | `src/lib/assistant/chat_tools.py:107-110` |
| [`stream_chat_with_tools`](#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream a turn that may call the *enabled* tools. | `src/lib/assistant/chat_tools.py:234-248` |
| [`CITATION_GUIDANCE`](#interface-CITATION_GUIDANCE) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:41-46` |
| [`ChatToolError`](#interface-ChatToolError) | class | ×0 | ×0 | The tool server refused the message itself, not a tool that failed. | `src/lib/assistant/chat_tools.py:85-86` |
| [`TOOL_GUIDANCE`](#interface-TOOL_GUIDANCE) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:36-40` |
| [`UNSEEN_DRAFT`](#interface-UNSEEN_DRAFT) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:47-51` |
| [`list_tools`](#interface-list_tools) | function | ×0 | ×0 | The tools of the chat route among *enabled*; a name it does not offer is no error. | `src/lib/assistant/chat_tools.py:113-117` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:34` |

<a id="interface-ChatTools"></a>

**`ChatTools`** · `src/lib/assistant/chat_tools.py:121-231` · class · ×1 files · ×1 uses

```python
class ChatTools
```

Runs the calls of one turn. Its labels stay unique across all of the turn's calls.

<a id="interface-ToolOptions"></a>

**`ToolOptions`** · `src/lib/assistant/chat_tools.py:78-82` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

The per-request settings the browser owns.

<a id="interface-offered_tools"></a>

**`offered_tools`** · `src/lib/assistant/chat_tools.py:107-110` · function · ×1 files · ×1 uses

```python
async def offered_tools(chat_id: str = "", *, has_host_access: bool) -> list[Tool]
```

Every tool of the chat route for such a login.

<a id="interface-stream_chat_with_tools"></a>

**`stream_chat_with_tools`** · `src/lib/assistant/chat_tools.py:234-248` · function · ×1 files · ×1 uses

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

**`CITATION_GUIDANCE`** · `src/lib/assistant/chat_tools.py:41-46` · constant · ×0 files · ×0 uses

```python
CITATION_GUIDANCE
```

<a id="interface-ChatToolError"></a>

**`ChatToolError`** · `src/lib/assistant/chat_tools.py:85-86` · class · ×0 files · ×0 uses

```python
class ChatToolError(RuntimeError)
```

The tool server refused the message itself, not a tool that failed.

<a id="interface-TOOL_GUIDANCE"></a>

**`TOOL_GUIDANCE`** · `src/lib/assistant/chat_tools.py:36-40` · constant · ×0 files · ×0 uses

```python
TOOL_GUIDANCE
```

<a id="interface-UNSEEN_DRAFT"></a>

**`UNSEEN_DRAFT`** · `src/lib/assistant/chat_tools.py:47-51` · constant · ×0 files · ×0 uses

```python
UNSEEN_DRAFT
```

<a id="interface-list_tools"></a>

**`list_tools`** · `src/lib/assistant/chat_tools.py:113-117` · function · ×0 files · ×0 uses

```python
async def list_tools(chat_id: str, enabled: list[str], *, has_host_access: bool) -> list[Tool]
```

The tools of the chat route among *enabled*; a name it does not offer is no error.

<a id="interface-logger"></a>

**`logger`** · `src/lib/assistant/chat_tools.py:34` · constant · ×0 files · ×0 uses

```python
logger
```
