# `src/lib/assistant/sandbox_service.py`

Coordinate workspace snapshots and durable rich sandbox outputs.

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/agent_sandbox_adapter.py`](agent_sandbox_adapter.py.md)
- [`src/lib/content/chat_store.py`](../content/chat_store.py.md)
- [`src/lib/content/sandbox_store.py`](../content/sandbox_store.py.md)
- [`src/lib/foundation/async_utils.py`](../foundation/async_utils.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/assets.py`](../../backend/routes/assets.py.md)
- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/lib/assistant/chat_cleanup.py`](chat_cleanup.py.md)
- [`src/lib/assistant/plots.py`](plots.py.md)
- [`src/lib/assistant/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/assistant/tool_context.py`](tool_context.py.md)
- [`src/lib/assistant/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SandboxService`](#interface-SandboxService) | class | ×5 | ×8 | Architecture & Behavior. | `src/lib/assistant/sandbox_service.py:170-514` |
| [`PLOTLY_MEDIA_TYPE`](#interface-PLOTLY_MEDIA_TYPE) | constant | ×3 | ×3 |  | `src/lib/assistant/sandbox_service.py:54` |
| [`PROMPT_MAX_LEN`](#interface-PROMPT_MAX_LEN) | constant | ×1 | ×1 |  | `src/lib/assistant/sandbox_service.py:47` |
| [`SANDBOX_PLOT_SCOPE`](#interface-SANDBOX_PLOT_SCOPE) | constant | ×1 | ×1 |  | `src/lib/assistant/sandbox_service.py:53` |
| [`SCRIPT_TIMEOUT_SECONDS`](#interface-SCRIPT_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/assistant/sandbox_service.py:48` |
| [`SandboxRuntimeState`](#interface-SandboxRuntimeState) | class | ×1 | ×1 | Per-slot locks and the asset lock of this process. | `src/lib/assistant/sandbox_service.py:106-112` |
| [`WORKSPACE_AGENT_SCOPE`](#interface-WORKSPACE_AGENT_SCOPE) | constant | ×1 | ×1 |  | `src/lib/assistant/sandbox_service.py:52` |
| [`KNOWN_SANDBOX_SCOPES`](#interface-KNOWN_SANDBOX_SCOPES) | constant | ×0 | ×0 |  | `src/lib/assistant/sandbox_service.py:55` |
| [`MAX_INLINE_TEXT_CHARS`](#interface-MAX_INLINE_TEXT_CHARS) | constant | ×0 | ×0 |  | `src/lib/assistant/sandbox_service.py:51` |
| [`MAX_OUTPUTS`](#interface-MAX_OUTPUTS) | constant | ×0 | ×0 |  | `src/lib/assistant/sandbox_service.py:50` |
| [`SandboxOutputRecord`](#interface-SandboxOutputRecord) | class | ×0 | ×0 |  | `src/lib/assistant/sandbox_service.py:62-68` |
| [`SandboxServiceError`](#interface-SandboxServiceError) | class | ×0 | ×0 |  | `src/lib/assistant/sandbox_service.py:58-59` |
| [`SandboxToolResult`](#interface-SandboxToolResult) | class | ×0 | ×0 | One workspace-agent run; its JSON dump is the stored run record result. | `src/lib/assistant/sandbox_service.py:71-103` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/assistant/sandbox_service.py:46` |
| [`write_temp_tar`](#interface-write_temp_tar) | function | ×0 | ×0 | Write *content* to a fresh temporary `.tar` file and return its path, removing it again on failure. | `src/lib/assistant/sandbox_service.py:131-141` |

<a id="interface-SandboxService"></a>

**`SandboxService`** · `src/lib/assistant/sandbox_service.py:170-514` · class · ×5 files · ×8 uses

```python
class SandboxService
```

Architecture & Behavior.

Invocation:
    Materialize Gigachad workspace bytes, then call the native sandbox seam.
Persistence:
    Persist a run's workspace snapshot, outputs and record when it returns.
Safety:
    Contain native failures, remove restore files, and release every native run.

<a id="interface-PLOTLY_MEDIA_TYPE"></a>

**`PLOTLY_MEDIA_TYPE`** · `src/lib/assistant/sandbox_service.py:54` · constant · ×3 files · ×3 uses

```python
PLOTLY_MEDIA_TYPE
```

<a id="interface-PROMPT_MAX_LEN"></a>

**`PROMPT_MAX_LEN`** · `src/lib/assistant/sandbox_service.py:47` · constant · ×1 files · ×1 uses

```python
PROMPT_MAX_LEN
```

<a id="interface-SANDBOX_PLOT_SCOPE"></a>

**`SANDBOX_PLOT_SCOPE`** · `src/lib/assistant/sandbox_service.py:53` · constant · ×1 files · ×1 uses

```python
SANDBOX_PLOT_SCOPE
```

<a id="interface-SCRIPT_TIMEOUT_SECONDS"></a>

**`SCRIPT_TIMEOUT_SECONDS`** · `src/lib/assistant/sandbox_service.py:48` · constant · ×1 files · ×1 uses

```python
SCRIPT_TIMEOUT_SECONDS
```

<a id="interface-SandboxRuntimeState"></a>

**`SandboxRuntimeState`** · `src/lib/assistant/sandbox_service.py:106-112` · class · ×1 files · ×1 uses

```python
class SandboxRuntimeState
```

Per-slot locks and the asset lock of this process.

<a id="interface-WORKSPACE_AGENT_SCOPE"></a>

**`WORKSPACE_AGENT_SCOPE`** · `src/lib/assistant/sandbox_service.py:52` · constant · ×1 files · ×1 uses

```python
WORKSPACE_AGENT_SCOPE
```

<a id="interface-KNOWN_SANDBOX_SCOPES"></a>

**`KNOWN_SANDBOX_SCOPES`** · `src/lib/assistant/sandbox_service.py:55` · constant · ×0 files · ×0 uses

```python
KNOWN_SANDBOX_SCOPES
```

<a id="interface-MAX_INLINE_TEXT_CHARS"></a>

**`MAX_INLINE_TEXT_CHARS`** · `src/lib/assistant/sandbox_service.py:51` · constant · ×0 files · ×0 uses

```python
MAX_INLINE_TEXT_CHARS
```

<a id="interface-MAX_OUTPUTS"></a>

**`MAX_OUTPUTS`** · `src/lib/assistant/sandbox_service.py:50` · constant · ×0 files · ×0 uses

```python
MAX_OUTPUTS
```

<a id="interface-SandboxOutputRecord"></a>

**`SandboxOutputRecord`** · `src/lib/assistant/sandbox_service.py:62-68` · class · ×0 files · ×0 uses

```python
class SandboxOutputRecord(BaseModel)
```

<a id="interface-SandboxServiceError"></a>

**`SandboxServiceError`** · `src/lib/assistant/sandbox_service.py:58-59` · class · ×0 files · ×0 uses

```python
class SandboxServiceError(RuntimeError)
```

<a id="interface-SandboxToolResult"></a>

**`SandboxToolResult`** · `src/lib/assistant/sandbox_service.py:71-103` · class · ×0 files · ×0 uses

```python
class SandboxToolResult(BaseModel)
```

One workspace-agent run; its JSON dump is the stored run record result.

<a id="interface-logger"></a>

**`logger`** · `src/lib/assistant/sandbox_service.py:46` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-write_temp_tar"></a>

**`write_temp_tar`** · `src/lib/assistant/sandbox_service.py:131-141` · function · ×0 files · ×0 uses

```python
def write_temp_tar(content: bytes, prefix: str) -> str
```

Write *content* to a fresh temporary `.tar` file and return its path, removing it again on failure.
