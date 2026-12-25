# `src/config.py`

Backend settings from the environment: storage folders, allowed browser origins, deployment mode and model keys.

Consumes:
- `GIGACHAD_*` variables, `XDG_STATE_HOME`, `PI_CODING_AGENT_DIR`, `MEMORY_STORE_ROOT`, `OLLAMA_BASE_URL` and `MINERU_SERVER_URL`

Provides:
- Storage roots for documents and workbench files, and the state directory
- Pi's agent folder and the memory store for all Python code; an unset or empty variable gives the default below `~/.pi`
- Whether the process runs as production, development or a task preview

Invariants:
- The allowed-origins list holds only the owner's entries; the desktop app's origin is trusted separately and never listed
- No production model may be named here: helper models come from `model-defaults.yaml`, chats use the user's last model

Facts:
- The origin list defaults to `*`, which production counts as unsafe
- Folders, origins and service URLs are read once at import; mode checks, the state directory, Pi's agent folder and the memory store are read on every call: no constant may hold a path made from them
- A preview is recognised by the variable `FACTORY_SANDBOX_ENV` being set, whatever its value
- Without `MINERU_SERVER_URL` the backend parses PDFs locally, one process per PDF

## Directory

- [`src/`](../src.md)

## Imported by

- [`src/backend/identity.py`](backend/identity.py.md)
- [`src/backend/routes/deps.py`](backend/routes/deps.py.md)
- [`src/backend/routes/pi.py`](backend/routes/pi.py.md)
- [`src/backend/routes/workbench.py`](backend/routes/workbench.py.md)
- [`src/backend/server.py`](backend/server.py.md)
- [`src/backend/websocket_origin.py`](backend/websocket_origin.py.md)
- [`src/lib/attachment_materialize.py`](lib/attachment_materialize.py.md)
- [`src/lib/database_copy.py`](lib/database_copy.py.md)
- [`src/lib/document_library.py`](lib/document_library.py.md)
- [`src/lib/factory_changes.py`](lib/factory_changes.py.md)
- [`src/lib/factory_preview.py`](lib/factory_preview.py.md)
- [`src/lib/factory_sessions.py`](lib/factory_sessions.py.md)
- [`src/lib/genai_host.py`](lib/genai_host.py.md)
- [`src/lib/host_access.py`](lib/host_access.py.md)
- [`src/lib/latex_templates.py`](lib/latex_templates.py.md)
- [`src/lib/mineru.py`](lib/mineru.py.md)
- [`src/lib/model_provider_store.py`](lib/model_provider_store.py.md)
- [`src/lib/ollama_models.py`](lib/ollama_models.py.md)
- [`src/lib/pi_models_json.py`](lib/pi_models_json.py.md)
- [`src/lib/pi_session_files.py`](lib/pi_session_files.py.md)
- [`src/lib/preview_plans.py`](lib/preview_plans.py.md)
- [`src/lib/project_rename.py`](lib/project_rename.py.md)
- [`src/lib/prompt_store.py`](lib/prompt_store.py.md)
- [`src/lib/references.py`](lib/references.py.md)
- [`src/lib/research.py`](lib/research.py.md)
- [`src/lib/thread_owners.py`](lib/thread_owners.py.md)
- [`src/lib/thread_workspaces.py`](lib/thread_workspaces.py.md)
- [`src/lib/usage_report.py`](lib/usage_report.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pi_agent_dir`](#interface-pi_agent_dir) | function | ×6 | ×8 | Pi's agent folder, `PI_CODING_AGENT_DIR` or `~/.pi/agent`, resolved on every call. | `src/config.py:27-29` |
| [`state_dir`](#interface-state_dir) | function | ×5 | ×6 | Gigachad's state directory under `XDG_STATE_HOME`, resolved on every call. | `src/config.py:22-24` |
| [`memory_store_root`](#interface-memory_store_root) | function | ×3 | ×3 | The memory store's folder, `MEMORY_STORE_ROOT` or `~/.pi/memory_store`, resolved on every call. | `src/config.py:32-34` |
| [`CORS_ORIGINS`](#interface-CORS_ORIGINS) | constant | ×2 | ×6 |  | `src/config.py:19` |
| [`DESKTOP_APP_ORIGIN`](#interface-DESKTOP_APP_ORIGIN) | constant | ×2 | ×2 |  | `src/config.py:70` |
| [`DOCUMENTS`](#interface-DOCUMENTS) | constant | ×2 | ×3 |  | `src/config.py:12` |
| [`OLLAMA_BASE_URL`](#interface-OLLAMA_BASE_URL) | constant | ×2 | ×4 |  | `src/config.py:87` |
| [`FACTORY_SANDBOX_VARIABLE`](#interface-FACTORY_SANDBOX_VARIABLE) | constant | ×1 | ×1 |  | `src/config.py:54` |
| [`MINERU_SERVER_URL`](#interface-MINERU_SERVER_URL) | constant | ×1 | ×2 |  | `src/config.py:91` |
| [`MODEL_DEFAULT_KEYS`](#interface-MODEL_DEFAULT_KEYS) | constant | ×1 | ×1 |  | `src/config.py:83` |
| [`TEST_MODEL`](#interface-TEST_MODEL) | constant | ×1 | ×1 |  | `src/config.py:85` |
| [`is_cors_unsafe_for_production`](#interface-is_cors_unsafe_for_production) | function | ×1 | ×1 | Whether production would let any web page call the API: identity comes from the tailnet, not a cookie. | `src/config.py:73-75` |
| [`is_development`](#interface-is_development) | function | ×1 | ×1 | Whether this process runs as a local development checkout. | `src/config.py:42-44` |
| [`is_preview`](#interface-is_preview) | function | ×1 | ×1 | Whether this backend runs in a preview, beside the instance that owns the real state. | `src/config.py:57-59` |
| [`own_threads_file`](#interface-own_threads_file) | function | ×1 | ×1 | The JSON list of the threads a preview may change, written by genai-host; None when threads are not restricted. | `src/config.py:62-65` |
| [`session_owner_login`](#interface-session_owner_login) | function | ×1 | ×1 | The `users.tailscale_login` whose user the session sweep adopts for; None when unset or empty. | `src/config.py:47-49` |
| [`REMOTE_ROOT`](#interface-REMOTE_ROOT) | constant | ×0 | ×0 |  | `src/config.py:11` |
| [`TEMPLATES`](#interface-TEMPLATES) | constant | ×0 | ×0 |  | `src/config.py:16` |
| [`WORKBENCH`](#interface-WORKBENCH) | constant | ×0 | ×0 |  | `src/config.py:14` |
| [`is_production`](#interface-is_production) | function | ×0 | ×0 | Whether this process runs as the production deployment. | `src/config.py:37-39` |

<a id="interface-pi_agent_dir"></a>

**`pi_agent_dir`** · `src/config.py:27-29` · function · ×6 files · ×8 uses

```python
def pi_agent_dir() -> Path
```

Pi's agent folder, `PI_CODING_AGENT_DIR` or `~/.pi/agent`, resolved on every call.

<a id="interface-state_dir"></a>

**`state_dir`** · `src/config.py:22-24` · function · ×5 files · ×6 uses

```python
def state_dir() -> Path
```

Gigachad's state directory under `XDG_STATE_HOME`, resolved on every call.

<a id="interface-memory_store_root"></a>

**`memory_store_root`** · `src/config.py:32-34` · function · ×3 files · ×3 uses

```python
def memory_store_root() -> Path
```

The memory store's folder, `MEMORY_STORE_ROOT` or `~/.pi/memory_store`, resolved on every call.

<a id="interface-CORS_ORIGINS"></a>

**`CORS_ORIGINS`** · `src/config.py:19` · constant · ×2 files · ×6 uses

```python
CORS_ORIGINS
```

<a id="interface-DESKTOP_APP_ORIGIN"></a>

**`DESKTOP_APP_ORIGIN`** · `src/config.py:70` · constant · ×2 files · ×2 uses

```python
DESKTOP_APP_ORIGIN
```

<a id="interface-DOCUMENTS"></a>

**`DOCUMENTS`** · `src/config.py:12` · constant · ×2 files · ×3 uses

```python
DOCUMENTS
```

<a id="interface-OLLAMA_BASE_URL"></a>

**`OLLAMA_BASE_URL`** · `src/config.py:87` · constant · ×2 files · ×4 uses

```python
OLLAMA_BASE_URL
```

<a id="interface-FACTORY_SANDBOX_VARIABLE"></a>

**`FACTORY_SANDBOX_VARIABLE`** · `src/config.py:54` · constant · ×1 files · ×1 uses

```python
FACTORY_SANDBOX_VARIABLE
```

<a id="interface-MINERU_SERVER_URL"></a>

**`MINERU_SERVER_URL`** · `src/config.py:91` · constant · ×1 files · ×2 uses

```python
MINERU_SERVER_URL
```

<a id="interface-MODEL_DEFAULT_KEYS"></a>

**`MODEL_DEFAULT_KEYS`** · `src/config.py:83` · constant · ×1 files · ×1 uses

```python
MODEL_DEFAULT_KEYS
```

<a id="interface-TEST_MODEL"></a>

**`TEST_MODEL`** · `src/config.py:85` · constant · ×1 files · ×1 uses

```python
TEST_MODEL
```

<a id="interface-is_cors_unsafe_for_production"></a>

**`is_cors_unsafe_for_production`** · `src/config.py:73-75` · function · ×1 files · ×1 uses

```python
def is_cors_unsafe_for_production() -> bool
```

Whether production would let any web page call the API: identity comes from the tailnet, not a cookie.

<a id="interface-is_development"></a>

**`is_development`** · `src/config.py:42-44` · function · ×1 files · ×1 uses

```python
def is_development() -> bool
```

Whether this process runs as a local development checkout.

<a id="interface-is_preview"></a>

**`is_preview`** · `src/config.py:57-59` · function · ×1 files · ×1 uses

```python
def is_preview() -> bool
```

Whether this backend runs in a preview, beside the instance that owns the real state.

<a id="interface-own_threads_file"></a>

**`own_threads_file`** · `src/config.py:62-65` · function · ×1 files · ×1 uses

```python
def own_threads_file() -> Path | None
```

The JSON list of the threads a preview may change, written by genai-host; None when threads are not restricted.

<a id="interface-session_owner_login"></a>

**`session_owner_login`** · `src/config.py:47-49` · function · ×1 files · ×1 uses

```python
def session_owner_login() -> str | None
```

The `users.tailscale_login` whose user the session sweep adopts for; None when unset or empty.

<a id="interface-REMOTE_ROOT"></a>

**`REMOTE_ROOT`** · `src/config.py:11` · constant · ×0 files · ×0 uses

```python
REMOTE_ROOT
```

<a id="interface-TEMPLATES"></a>

**`TEMPLATES`** · `src/config.py:16` · constant · ×0 files · ×0 uses

```python
TEMPLATES
```

<a id="interface-WORKBENCH"></a>

**`WORKBENCH`** · `src/config.py:14` · constant · ×0 files · ×0 uses

```python
WORKBENCH
```

<a id="interface-is_production"></a>

**`is_production`** · `src/config.py:37-39` · function · ×0 files · ×0 uses

```python
def is_production() -> bool
```

Whether this process runs as the production deployment.
