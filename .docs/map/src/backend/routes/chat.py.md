# `src/backend/routes/chat.py`

Streams one reply of the app's plain model chat, with or without the built-in tools.

This serves the chat that talks to a model directly, not the agent threads run by Pi. The browser sends the message with the earlier conversation and the tools it allows; the answer streams back as server-sent events.

Consumes:
- The conversation from the request: this route reads no history from the store
- Uploaded images named by storage key, or by bare file name for the open chat
- The chat skills a message calls by opening with `$<name>`
- The user's default vision model, used when a called skill needs vision and the chosen model sees no images

Provides:
- A plain completion stream when `tools` is empty or a skill is called, the tool loop's event stream otherwise
- The list of chat skills

Facts:
- A called skill's instructions replace the system prompt and no tool loop runs
- A skill that needs an image is refused with 400 when none is attached
- A turn with `draws_diagrams` gets `templates/thread/diagrams.md` appended to the system prompt
- Reading and downscaling images and building the plain completion's messages run off the event loop

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/config.py`](../../config.py.md)
- [`src/lib/assistant/chat_skills.py`](../../lib/assistant/chat_skills.py.md)
- [`src/lib/assistant/chat_tools.py`](../../lib/assistant/chat_tools.py.md)
- [`src/lib/assistant/image_paths.py`](../../lib/assistant/image_paths.py.md)
- [`src/lib/assistant/sandbox_files.py`](../../lib/assistant/sandbox_files.py.md)
- [`src/lib/model_access/completions.py`](../../lib/model_access/completions.py.md)
- [`src/lib/model_access/pi_models.py`](../../lib/model_access/pi_models.py.md)
- [`src/lib/model_access/reasoning_levels.py`](../../lib/model_access/reasoning_levels.py.md)
- [`src/lib/storage/asset_store.py`](../../lib/storage/asset_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatRequest`](#interface-ChatRequest) | class | ×0 | ×0 |  | `src/backend/routes/chat.py:59-74` |
| [`ChatSkillEntry`](#interface-ChatSkillEntry) | class | ×0 | ×0 |  | `src/backend/routes/chat.py:42-44` |
| [`chat`](#interface-chat) | function | ×0 | ×0 | Stream a completion as SSE, running the tool loop when `req.tools` is non-empty. | `src/backend/routes/chat.py:91-131` |
| [`get_chat_skills`](#interface-get_chat_skills) | function | ×0 | ×0 | The skills a message calls by opening with `$&lt;name>`. | `src/backend/routes/chat.py:48-50` |
| [`get_chat_tools`](#interface-get_chat_tools) | function | ×0 | ×0 | The names of the tools this login's chats may enable: genai-host's list (`chatTools.ts`). | `src/backend/routes/chat.py:54-56` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/chat.py:34` |

<a id="interface-ChatRequest"></a>

**`ChatRequest`** · `src/backend/routes/chat.py:59-74` · class · ×0 files · ×0 uses

```python
class ChatRequest(BaseModel)
```

<a id="interface-ChatSkillEntry"></a>

**`ChatSkillEntry`** · `src/backend/routes/chat.py:42-44` · class · ×0 files · ×0 uses

```python
class ChatSkillEntry(BaseModel)
```

<a id="interface-chat"></a>

**`chat`** · `src/backend/routes/chat.py:91-131` · function · ×0 files · ×0 uses

```python
async def chat(
    req: ChatRequest,
    assets: Annotated[AssetStore, Depends(get_asset_store)],
    files: Annotated[SandboxFiles, Depends(get_sandbox_files)],
    model_defaults: Annotated[dict[str, str], Depends(get_model_defaults)],
    identity: Annotated[RequestIdentity, Depends(get_request_identity)],
) -> EventSourceResponse
```

Stream a completion as SSE, running the tool loop when `req.tools` is non-empty.

<a id="interface-get_chat_skills"></a>

**`get_chat_skills`** · `src/backend/routes/chat.py:48-50` · function · ×0 files · ×0 uses

```python
def get_chat_skills() -> list[ChatSkillEntry]
```

The skills a message calls by opening with `$<name>`.

<a id="interface-get_chat_tools"></a>

**`get_chat_tools`** · `src/backend/routes/chat.py:54-56` · function · ×0 files · ×0 uses

```python
async def get_chat_tools(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> list[str]
```

The names of the tools this login's chats may enable: genai-host's list (`chatTools.ts`).

<a id="interface-router"></a>

**`router`** · `src/backend/routes/chat.py:34` · constant · ×0 files · ×0 uses

```python
router
```
