# `src/lib/sandbox_service.py`

Runs agent tasks and scripts in an isolated sandbox and keeps each chat's workspace between runs.

A chat's sandbox workspace is saved as a snapshot after each run the runner returned and restored before the next. Each chat has one workspace per scope, a name that separates uses such as plotting from general work. Runner failures become a failed tool result instead of breaking the chat.

Consumes:
- The agent_sandbox package, through its adapter, which executes the runs
- The asset store for snapshots and outputs, addressed by content hash
- The sandbox store for run records and manifests, which describe a saved workspace
- Chat metadata, which lists the sandbox files each stored chat's messages show

Provides:
- One task run per tool call: a repeated call returns the recorded result
- One-off script execution without workspace or secrets
- Output texts of a result by media type
- Deletion of a chat's sandbox state, and of given files, that spares files another sandbox record names or a stored chat shows

Invariants:
- Runs of the same chat and scope never overlap within this process
- Assets are written before the manifest that names them
- Storing a run and collecting unused assets exclude each other through one lock
- Every scope in use must be in the list of known scopes, or deleting a chat leaves its state behind
- A workspace snapshot's hash must match its manifest, otherwise the run is refused

State:
- Locks live in process memory; snapshots, outputs and records live in the stores

Facts:
- A failed run is recorded too, so repeating its tool call returns the failure instead of trying again
- A run that could not be stored has no record, so repeating it runs again
- A cancelled caller does not stop the sandbox run: it finishes and is released in the background
- A run whose runner raised (timeout, container error, bad manifest) leaves the active snapshot as it was; a run the runner returned with status `failed` carries a manifest, so its workspace becomes the active one
- The active snapshot is read before the runner is called, so two processes running one scope both start from the same snapshot and the last to finish wins
- The result lists at most 20 outputs, and inline text is cut at 8000 characters while the stored asset is whole
- A plot.json in the workspace that holds a JSON object is attached as a chart to every returned run, also when an earlier run wrote it
- While any stored chat is unreadable no sandbox file is deleted, only the records; such files stay behind for good unless a later deleted chat names them

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/agent_sandbox_adapter.py`](agent_sandbox_adapter.py.md)
- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/async_utils.py`](async_utils.py.md)
- [`src/lib/chat_store.py`](chat_store.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/sandbox_store.py`](sandbox_store.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/assets.py`](../backend/routes/assets.py.md)
- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/lib/chat_cleanup.py`](chat_cleanup.py.md)
- [`src/lib/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/tool_context.py`](tool_context.py.md)
- [`src/lib/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SandboxService`](#interface-SandboxService) | class | ×5 | ×8 | Architecture & Behavior. | `src/lib/sandbox_service.py:170-514` |
| [`PLOTLY_MEDIA_TYPE`](#interface-PLOTLY_MEDIA_TYPE) | constant | ×3 | ×3 |  | `src/lib/sandbox_service.py:54` |
| [`PROMPT_MAX_LEN`](#interface-PROMPT_MAX_LEN) | constant | ×1 | ×1 |  | `src/lib/sandbox_service.py:47` |
| [`SANDBOX_PLOT_SCOPE`](#interface-SANDBOX_PLOT_SCOPE) | constant | ×1 | ×1 |  | `src/lib/sandbox_service.py:53` |
| [`SandboxRuntimeState`](#interface-SandboxRuntimeState) | class | ×1 | ×1 | Per-slot locks and the asset lock of this process. | `src/lib/sandbox_service.py:106-112` |
| [`WORKSPACE_AGENT_SCOPE`](#interface-WORKSPACE_AGENT_SCOPE) | constant | ×1 | ×1 |  | `src/lib/sandbox_service.py:52` |
| [`KNOWN_SANDBOX_SCOPES`](#interface-KNOWN_SANDBOX_SCOPES) | constant | ×0 | ×0 |  | `src/lib/sandbox_service.py:55` |
| [`MAX_INLINE_TEXT_CHARS`](#interface-MAX_INLINE_TEXT_CHARS) | constant | ×0 | ×0 |  | `src/lib/sandbox_service.py:51` |
| [`MAX_OUTPUTS`](#interface-MAX_OUTPUTS) | constant | ×0 | ×0 |  | `src/lib/sandbox_service.py:50` |
| [`SCRIPT_TIMEOUT_SECONDS`](#interface-SCRIPT_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/sandbox_service.py:48` |
| [`SandboxOutputRecord`](#interface-SandboxOutputRecord) | class | ×0 | ×0 |  | `src/lib/sandbox_service.py:62-68` |
| [`SandboxServiceError`](#interface-SandboxServiceError) | class | ×0 | ×0 |  | `src/lib/sandbox_service.py:58-59` |
| [`SandboxToolResult`](#interface-SandboxToolResult) | class | ×0 | ×0 | One workspace-agent run; its JSON dump is the stored run record result. | `src/lib/sandbox_service.py:71-103` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/sandbox_service.py:46` |
| [`write_temp_tar`](#interface-write_temp_tar) | function | ×0 | ×0 | Write *content* to a fresh temporary `.tar` file and return its path, removing it again on failure. | `src/lib/sandbox_service.py:131-141` |

<a id="interface-SandboxService"></a>

**`SandboxService`** · `src/lib/sandbox_service.py:170-514` · class · ×5 files · ×8 uses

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

**`PLOTLY_MEDIA_TYPE`** · `src/lib/sandbox_service.py:54` · constant · ×3 files · ×3 uses

```python
PLOTLY_MEDIA_TYPE
```

<a id="interface-PROMPT_MAX_LEN"></a>

**`PROMPT_MAX_LEN`** · `src/lib/sandbox_service.py:47` · constant · ×1 files · ×1 uses

```python
PROMPT_MAX_LEN
```

<a id="interface-SANDBOX_PLOT_SCOPE"></a>

**`SANDBOX_PLOT_SCOPE`** · `src/lib/sandbox_service.py:53` · constant · ×1 files · ×1 uses

```python
SANDBOX_PLOT_SCOPE
```

<a id="interface-SandboxRuntimeState"></a>

**`SandboxRuntimeState`** · `src/lib/sandbox_service.py:106-112` · class · ×1 files · ×1 uses

```python
class SandboxRuntimeState
```

Per-slot locks and the asset lock of this process.

<a id="interface-WORKSPACE_AGENT_SCOPE"></a>

**`WORKSPACE_AGENT_SCOPE`** · `src/lib/sandbox_service.py:52` · constant · ×1 files · ×1 uses

```python
WORKSPACE_AGENT_SCOPE
```

<a id="interface-KNOWN_SANDBOX_SCOPES"></a>

**`KNOWN_SANDBOX_SCOPES`** · `src/lib/sandbox_service.py:55` · constant · ×0 files · ×0 uses

```python
KNOWN_SANDBOX_SCOPES
```

<a id="interface-MAX_INLINE_TEXT_CHARS"></a>

**`MAX_INLINE_TEXT_CHARS`** · `src/lib/sandbox_service.py:51` · constant · ×0 files · ×0 uses

```python
MAX_INLINE_TEXT_CHARS
```

<a id="interface-MAX_OUTPUTS"></a>

**`MAX_OUTPUTS`** · `src/lib/sandbox_service.py:50` · constant · ×0 files · ×0 uses

```python
MAX_OUTPUTS
```

<a id="interface-SCRIPT_TIMEOUT_SECONDS"></a>

**`SCRIPT_TIMEOUT_SECONDS`** · `src/lib/sandbox_service.py:48` · constant · ×0 files · ×0 uses

```python
SCRIPT_TIMEOUT_SECONDS
```

<a id="interface-SandboxOutputRecord"></a>

**`SandboxOutputRecord`** · `src/lib/sandbox_service.py:62-68` · class · ×0 files · ×0 uses

```python
class SandboxOutputRecord(BaseModel)
```

<a id="interface-SandboxServiceError"></a>

**`SandboxServiceError`** · `src/lib/sandbox_service.py:58-59` · class · ×0 files · ×0 uses

```python
class SandboxServiceError(RuntimeError)
```

<a id="interface-SandboxToolResult"></a>

**`SandboxToolResult`** · `src/lib/sandbox_service.py:71-103` · class · ×0 files · ×0 uses

```python
class SandboxToolResult(BaseModel)
```

One workspace-agent run; its JSON dump is the stored run record result.

<a id="interface-logger"></a>

**`logger`** · `src/lib/sandbox_service.py:46` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-write_temp_tar"></a>

**`write_temp_tar`** · `src/lib/sandbox_service.py:131-141` · function · ×0 files · ×0 uses

```python
def write_temp_tar(content: bytes, prefix: str) -> str
```

Write *content* to a fresh temporary `.tar` file and return its path, removing it again on failure.
