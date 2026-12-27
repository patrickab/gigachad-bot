# `src/config.py`

Backend settings from the environment: storage folders, allowed browser origins, deployment mode and model keys.

Consumes:
- `GIGACHAD_*` variables, `XDG_STATE_HOME`, `PI_CODING_AGENT_DIR`, `MEMORY_STORE_ROOT`, `FACTORY_SANDBOX_ENV`, `OLLAMA_BASE_URL` and `MINERU_SERVER_URL`

Provides:
- Storage roots for documents and workbench files, the state directory, Pi's agent folder and the memory store folder
- Whether the process runs as production, development or a preview

Invariants:
- The allowed-origins list holds only the owner's entries; the app's Tauri origins are trusted separately and never listed
- No production model is to be named here: helper models come from `model-defaults.yaml`, chats use the user's last model

Facts:
- The test model named here also seeds the model defaults of a store that has none yet (`lib/model_access/model_provider_store.py`), production included
- The origin list defaults to `*`, which production counts as unsafe
- Folders under the storage root, origins and service URLs are read once at import; mode checks, the state directory and the Pi and memory folders are read on every call
- A preview is recognised by the variable `FACTORY_SANDBOX_ENV` being set, whatever its value
- Without `MINERU_SERVER_URL` the backend parses PDFs locally, one process per PDF

## Directory

- [`src/`](../src.md)

## Imported by

- [`factory/preview_seed.py`](../factory/preview_seed.py.md)
- [`src/backend/identity.py`](backend/identity.py.md)
- [`src/backend/preview_gate.py`](backend/preview_gate.py.md)
- [`src/backend/routes/chat.py`](backend/routes/chat.py.md)
- [`src/backend/routes/pi.py`](backend/routes/pi.py.md)
- [`src/backend/routes/tool_server.py`](backend/routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](backend/routes/workbench.py.md)
- [`src/backend/server.py`](backend/server.py.md)
- [`src/backend/ui.py`](backend/ui.py.md)
- [`src/backend/websocket_origin.py`](backend/websocket_origin.py.md)
- [`src/lib/content/attachment_materialize.py`](lib/content/attachment_materialize.py.md)
- [`src/lib/content/document_library.py`](lib/content/document_library.py.md)
- [`src/lib/content/document_service.py`](lib/content/document_service.py.md)
- [`src/lib/content/mineru.py`](lib/content/mineru.py.md)
- [`src/lib/content/project_rename.py`](lib/content/project_rename.py.md)
- [`src/lib/content/references.py`](lib/content/references.py.md)
- [`src/lib/factory_client/factory_changes.py`](lib/factory_client/factory_changes.py.md)
- [`src/lib/factory_client/mounted_repositories.py`](lib/factory_client/mounted_repositories.py.md)
- [`src/lib/foundation/file_lock.py`](lib/foundation/file_lock.py.md)
- [`src/lib/foundation/heavy_jobs.py`](lib/foundation/heavy_jobs.py.md)
- [`src/lib/host_files/host_access.py`](lib/host_files/host_access.py.md)
- [`src/lib/host_files/latex_templates.py`](lib/host_files/latex_templates.py.md)
- [`src/lib/machine_sync/login_sync.py`](lib/machine_sync/login_sync.py.md)
- [`src/lib/machine_sync/settings_sync.py`](lib/machine_sync/settings_sync.py.md)
- [`src/lib/model_access/genai_host.py`](lib/model_access/genai_host.py.md)
- [`src/lib/model_access/model_provider_store.py`](lib/model_access/model_provider_store.py.md)
- [`src/lib/model_access/ollama_models.py`](lib/model_access/ollama_models.py.md)
- [`src/lib/model_access/pi_models_json.py`](lib/model_access/pi_models_json.py.md)
- [`src/lib/model_access/pi_session_files.py`](lib/model_access/pi_session_files.py.md)
- [`src/lib/model_access/prompt_store.py`](lib/model_access/prompt_store.py.md)
- [`src/lib/model_access/usage_report.py`](lib/model_access/usage_report.py.md)
- [`src/lib/previews/preview_plans.py`](lib/previews/preview_plans.py.md)
- [`src/lib/previews/preview_runtime.py`](lib/previews/preview_runtime.py.md)
- [`src/lib/storage/database_copy.py`](lib/storage/database_copy.py.md)
- [`src/lib/threads/factory_agents_migration.py`](lib/threads/factory_agents_migration.py.md)
- [`src/lib/threads/factory_sessions.py`](lib/threads/factory_sessions.py.md)
- [`src/lib/threads/own_threads.py`](lib/threads/own_threads.py.md)
- [`src/lib/threads/spare_threads.py`](lib/threads/spare_threads.py.md)
- [`src/lib/threads/thread_owners.py`](lib/threads/thread_owners.py.md)
- [`src/lib/threads/thread_workspaces.py`](lib/threads/thread_workspaces.py.md)
- [`src/lib/threads/workbench_chats.py`](lib/threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pi_agent_dir`](#interface-pi_agent_dir) | function | ×7 | ×9 | Pi's agent folder, `PI_CODING_AGENT_DIR` or `~/.pi/agent`, resolved on every call. | `src/config.py:28-30` |
| [`state_dir`](#interface-state_dir) | function | ×7 | ×10 | Gigachad's state directory under `XDG_STATE_HOME`, resolved on every call. | `src/config.py:23-25` |
| [`is_preview`](#interface-is_preview) | function | ×4 | ×6 | Whether this backend runs in a preview, beside the instance that owns the real state. | `src/config.py:64-66` |
| [`APP_ORIGINS`](#interface-APP_ORIGINS) | constant | ×3 | ×3 |  | `src/config.py:78` |
| [`CORS_ORIGINS`](#interface-CORS_ORIGINS) | constant | ×3 | ×7 |  | `src/config.py:20` |
| [`is_production`](#interface-is_production) | function | ×3 | ×4 | Whether this process runs as the production deployment. | `src/config.py:38-40` |
| [`memory_store_root`](#interface-memory_store_root) | function | ×3 | ×3 | The memory store's folder, `MEMORY_STORE_ROOT` or `~/.pi/memory_store`, resolved on every call. | `src/config.py:33-35` |
| [`DOCUMENTS`](#interface-DOCUMENTS) | constant | ×2 | ×3 |  | `src/config.py:13` |
| [`is_development`](#interface-is_development) | function | ×2 | ×2 | Whether this process runs as a local development checkout. | `src/config.py:43-45` |
| [`FACTORY_SANDBOX_VARIABLE`](#interface-FACTORY_SANDBOX_VARIABLE) | constant | ×1 | ×1 |  | `src/config.py:61` |
| [`MINERU_SERVER_URL`](#interface-MINERU_SERVER_URL) | constant | ×1 | ×2 |  | `src/config.py:99` |
| [`MODEL_DEFAULT_KEYS`](#interface-MODEL_DEFAULT_KEYS) | constant | ×1 | ×1 |  | `src/config.py:91` |
| [`OLLAMA_BASE_URL`](#interface-OLLAMA_BASE_URL) | constant | ×1 | ×2 |  | `src/config.py:95` |
| [`TEMPLATES`](#interface-TEMPLATES) | constant | ×1 | ×1 |  | `src/config.py:17` |
| [`TEST_MODEL`](#interface-TEST_MODEL) | constant | ×1 | ×1 |  | `src/config.py:93` |
| [`WORKBENCH`](#interface-WORKBENCH) | constant | ×1 | ×1 |  | `src/config.py:15` |
| [`allowed_logins`](#interface-allowed_logins) | function | ×1 | ×1 | The Tailscale logins without host access that may use the app, in lower case; empty when unset. | `src/config.py:53-56` |
| [`is_cors_unsafe_for_production`](#interface-is_cors_unsafe_for_production) | function | ×1 | ×1 | Whether production would let any web page call the API: identity comes from the tailnet, not a cookie. | `src/config.py:81-83` |
| [`own_threads_file`](#interface-own_threads_file) | function | ×1 | ×1 | The JSON list of the threads a preview may change, written by genai-host; None when threads are not restricted. | `src/config.py:69-72` |
| [`session_owner_login`](#interface-session_owner_login) | function | ×1 | ×1 | The `users.tailscale_login` whose user the session sweep adopts for; None when unset or empty. | `src/config.py:48-50` |
| [`REMOTE_ROOT`](#interface-REMOTE_ROOT) | constant | ×0 | ×0 |  | `src/config.py:12` |

<a id="interface-pi_agent_dir"></a>

**`pi_agent_dir`** · `src/config.py:28-30` · function · ×7 files · ×9 uses

```python
def pi_agent_dir() -> Path
```

Pi's agent folder, `PI_CODING_AGENT_DIR` or `~/.pi/agent`, resolved on every call.

<a id="interface-state_dir"></a>

**`state_dir`** · `src/config.py:23-25` · function · ×7 files · ×10 uses

```python
def state_dir() -> Path
```

Gigachad's state directory under `XDG_STATE_HOME`, resolved on every call.

<a id="interface-is_preview"></a>

**`is_preview`** · `src/config.py:64-66` · function · ×4 files · ×6 uses

```python
def is_preview() -> bool
```

Whether this backend runs in a preview, beside the instance that owns the real state.

<a id="interface-APP_ORIGINS"></a>

**`APP_ORIGINS`** · `src/config.py:78` · constant · ×3 files · ×3 uses

```python
APP_ORIGINS
```

<a id="interface-CORS_ORIGINS"></a>

**`CORS_ORIGINS`** · `src/config.py:20` · constant · ×3 files · ×7 uses

```python
CORS_ORIGINS
```

<a id="interface-is_production"></a>

**`is_production`** · `src/config.py:38-40` · function · ×3 files · ×4 uses

```python
def is_production() -> bool
```

Whether this process runs as the production deployment.

<a id="interface-memory_store_root"></a>

**`memory_store_root`** · `src/config.py:33-35` · function · ×3 files · ×3 uses

```python
def memory_store_root() -> Path
```

The memory store's folder, `MEMORY_STORE_ROOT` or `~/.pi/memory_store`, resolved on every call.

<a id="interface-DOCUMENTS"></a>

**`DOCUMENTS`** · `src/config.py:13` · constant · ×2 files · ×3 uses

```python
DOCUMENTS
```

<a id="interface-is_development"></a>

**`is_development`** · `src/config.py:43-45` · function · ×2 files · ×2 uses

```python
def is_development() -> bool
```

Whether this process runs as a local development checkout.

<a id="interface-FACTORY_SANDBOX_VARIABLE"></a>

**`FACTORY_SANDBOX_VARIABLE`** · `src/config.py:61` · constant · ×1 files · ×1 uses

```python
FACTORY_SANDBOX_VARIABLE
```

<a id="interface-MINERU_SERVER_URL"></a>

**`MINERU_SERVER_URL`** · `src/config.py:99` · constant · ×1 files · ×2 uses

```python
MINERU_SERVER_URL
```

<a id="interface-MODEL_DEFAULT_KEYS"></a>

**`MODEL_DEFAULT_KEYS`** · `src/config.py:91` · constant · ×1 files · ×1 uses

```python
MODEL_DEFAULT_KEYS
```

<a id="interface-OLLAMA_BASE_URL"></a>

**`OLLAMA_BASE_URL`** · `src/config.py:95` · constant · ×1 files · ×2 uses

```python
OLLAMA_BASE_URL
```

<a id="interface-TEMPLATES"></a>

**`TEMPLATES`** · `src/config.py:17` · constant · ×1 files · ×1 uses

```python
TEMPLATES
```

<a id="interface-TEST_MODEL"></a>

**`TEST_MODEL`** · `src/config.py:93` · constant · ×1 files · ×1 uses

```python
TEST_MODEL
```

<a id="interface-WORKBENCH"></a>

**`WORKBENCH`** · `src/config.py:15` · constant · ×1 files · ×1 uses

```python
WORKBENCH
```

<a id="interface-allowed_logins"></a>

**`allowed_logins`** · `src/config.py:53-56` · function · ×1 files · ×1 uses

```python
def allowed_logins() -> frozenset[str]
```

The Tailscale logins without host access that may use the app, in lower case; empty when unset.

<a id="interface-is_cors_unsafe_for_production"></a>

**`is_cors_unsafe_for_production`** · `src/config.py:81-83` · function · ×1 files · ×1 uses

```python
def is_cors_unsafe_for_production() -> bool
```

Whether production would let any web page call the API: identity comes from the tailnet, not a cookie.

<a id="interface-own_threads_file"></a>

**`own_threads_file`** · `src/config.py:69-72` · function · ×1 files · ×1 uses

```python
def own_threads_file() -> Path | None
```

The JSON list of the threads a preview may change, written by genai-host; None when threads are not restricted.

<a id="interface-session_owner_login"></a>

**`session_owner_login`** · `src/config.py:48-50` · function · ×1 files · ×1 uses

```python
def session_owner_login() -> str | None
```

The `users.tailscale_login` whose user the session sweep adopts for; None when unset or empty.

<a id="interface-REMOTE_ROOT"></a>

**`REMOTE_ROOT`** · `src/config.py:12` · constant · ×0 files · ×0 uses

```python
REMOTE_ROOT
```
