# `src/config.py`

Backend settings from the environment: storage roots, state directory, CORS, production checks, session owner.

Consumes:
- environment variables

Provides:
- is_development, is_production, is_cors_unsafe_for_production
- session_owner_login (GIGACHAD_SESSION_OWNER_LOGIN): whose user the session sweep adopts for
- own_threads_file (GIGACHAD_OWN_THREADS_FILE): the list of threads a preview may change; None when unset or empty, then nothing is restricted
- state_dir(): <XDG_STATE_HOME or ~/.local/state>/gigachad-bot, the one home of that path; reads the environment on every call and creates nothing
- storage roots and service URLs

## Directory

- [`src/`](../src.md)

## Imported by

- [`src/backend/identity.py`](backend/identity.py.md)
- [`src/backend/routes/pi.py`](backend/routes/pi.py.md)
- [`src/backend/routes/workbench.py`](backend/routes/workbench.py.md)
- [`src/backend/server.py`](backend/server.py.md)
- [`src/backend/websocket_origin.py`](backend/websocket_origin.py.md)
- [`src/lib/attachment_materialize.py`](lib/attachment_materialize.py.md)
- [`src/lib/document_library.py`](lib/document_library.py.md)
- [`src/lib/factory_preview.py`](lib/factory_preview.py.md)
- [`src/lib/factory_sessions.py`](lib/factory_sessions.py.md)
- [`src/lib/latex_templates.py`](lib/latex_templates.py.md)
- [`src/lib/mineru.py`](lib/mineru.py.md)
- [`src/lib/model_provider_store.py`](lib/model_provider_store.py.md)
- [`src/lib/ollama_models.py`](lib/ollama_models.py.md)
- [`src/lib/pi_host.py`](lib/pi_host.py.md)
- [`src/lib/project_rename.py`](lib/project_rename.py.md)
- [`src/lib/prompt_store.py`](lib/prompt_store.py.md)
- [`src/lib/references.py`](lib/references.py.md)
- [`src/lib/research.py`](lib/research.py.md)
- [`src/lib/thread_owners.py`](lib/thread_owners.py.md)
- [`src/lib/thread_workspaces.py`](lib/thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`state_dir`](#interface-state_dir) | function | ×4 | ×5 | Gigachad's state directory under `XDG_STATE_HOME`, resolved on every call. | `src/config.py:21-23` |
| [`CORS_ORIGINS`](#interface-CORS_ORIGINS) | constant | ×2 | ×5 |  | `src/config.py:18` |
| [`DESKTOP_APP_ORIGIN`](#interface-DESKTOP_APP_ORIGIN) | constant | ×2 | ×2 |  | `src/config.py:43` |
| [`DOCUMENTS`](#interface-DOCUMENTS) | constant | ×2 | ×3 |  | `src/config.py:11` |
| [`OLLAMA_BASE_URL`](#interface-OLLAMA_BASE_URL) | constant | ×2 | ×4 |  | `src/config.py:60` |
| [`MINERU_SERVER_URL`](#interface-MINERU_SERVER_URL) | constant | ×1 | ×2 |  | `src/config.py:64` |
| [`MODEL_DEFAULT_KEYS`](#interface-MODEL_DEFAULT_KEYS) | constant | ×1 | ×1 |  | `src/config.py:56` |
| [`TEST_MODEL`](#interface-TEST_MODEL) | constant | ×1 | ×1 |  | `src/config.py:58` |
| [`is_cors_unsafe_for_production`](#interface-is_cors_unsafe_for_production) | function | ×1 | ×1 | Whether production would let any web page call the API: identity comes from the tailnet, not a cookie. | `src/config.py:46-48` |
| [`is_development`](#interface-is_development) | function | ×1 | ×1 | Whether this process runs as a local development checkout. | `src/config.py:31-33` |
| [`session_owner_login`](#interface-session_owner_login) | function | ×1 | ×1 | The `users.tailscale_login` whose user the session sweep adopts for; None when unset or empty. | `src/config.py:36-38` |
| [`REMOTE_ROOT`](#interface-REMOTE_ROOT) | constant | ×0 | ×0 |  | `src/config.py:10` |
| [`TEMPLATES`](#interface-TEMPLATES) | constant | ×0 | ×0 |  | `src/config.py:15` |
| [`WORKBENCH`](#interface-WORKBENCH) | constant | ×0 | ×0 |  | `src/config.py:13` |
| [`is_production`](#interface-is_production) | function | ×0 | ×0 | Whether this process runs as the production deployment. | `src/config.py:26-28` |

<a id="interface-state_dir"></a>

**`state_dir`** · `src/config.py:21-23` · function · ×4 files · ×5 uses

```python
def state_dir() -> Path
```

Gigachad's state directory under `XDG_STATE_HOME`, resolved on every call.

<a id="interface-CORS_ORIGINS"></a>

**`CORS_ORIGINS`** · `src/config.py:18` · constant · ×2 files · ×5 uses

```python
CORS_ORIGINS
```

<a id="interface-DESKTOP_APP_ORIGIN"></a>

**`DESKTOP_APP_ORIGIN`** · `src/config.py:43` · constant · ×2 files · ×2 uses

```python
DESKTOP_APP_ORIGIN
```

<a id="interface-DOCUMENTS"></a>

**`DOCUMENTS`** · `src/config.py:11` · constant · ×2 files · ×3 uses

```python
DOCUMENTS
```

<a id="interface-OLLAMA_BASE_URL"></a>

**`OLLAMA_BASE_URL`** · `src/config.py:60` · constant · ×2 files · ×4 uses

```python
OLLAMA_BASE_URL
```

<a id="interface-MINERU_SERVER_URL"></a>

**`MINERU_SERVER_URL`** · `src/config.py:64` · constant · ×1 files · ×2 uses

```python
MINERU_SERVER_URL
```

<a id="interface-MODEL_DEFAULT_KEYS"></a>

**`MODEL_DEFAULT_KEYS`** · `src/config.py:56` · constant · ×1 files · ×1 uses

```python
MODEL_DEFAULT_KEYS
```

<a id="interface-TEST_MODEL"></a>

**`TEST_MODEL`** · `src/config.py:58` · constant · ×1 files · ×1 uses

```python
TEST_MODEL
```

<a id="interface-is_cors_unsafe_for_production"></a>

**`is_cors_unsafe_for_production`** · `src/config.py:46-48` · function · ×1 files · ×1 uses

```python
def is_cors_unsafe_for_production() -> bool
```

Whether production would let any web page call the API: identity comes from the tailnet, not a cookie.

<a id="interface-is_development"></a>

**`is_development`** · `src/config.py:31-33` · function · ×1 files · ×1 uses

```python
def is_development() -> bool
```

Whether this process runs as a local development checkout.

<a id="interface-session_owner_login"></a>

**`session_owner_login`** · `src/config.py:36-38` · function · ×1 files · ×1 uses

```python
def session_owner_login() -> str | None
```

The `users.tailscale_login` whose user the session sweep adopts for; None when unset or empty.

<a id="interface-REMOTE_ROOT"></a>

**`REMOTE_ROOT`** · `src/config.py:10` · constant · ×0 files · ×0 uses

```python
REMOTE_ROOT
```

<a id="interface-TEMPLATES"></a>

**`TEMPLATES`** · `src/config.py:15` · constant · ×0 files · ×0 uses

```python
TEMPLATES
```

<a id="interface-WORKBENCH"></a>

**`WORKBENCH`** · `src/config.py:13` · constant · ×0 files · ×0 uses

```python
WORKBENCH
```

<a id="interface-is_production"></a>

**`is_production`** · `src/config.py:26-28` · function · ×0 files · ×0 uses

```python
def is_production() -> bool
```

Whether this process runs as the production deployment.
