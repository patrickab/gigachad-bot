# `src/backend/server.py`

The backend application: puts together all routes, browser access rules, background services and the built web app.
Entry: Backend app

The frontend's requests enter here, in production also those for its static files. At start it brings the database schema up to date and starts the background work, such as change notifications, document extraction, due factory plans and the adoption of terminal sessions; at shutdown it stops them again.

Consumes:
- Backend settings, above all the allowed browser origins and whether this backend runs in production, development or a preview
- The checks for unknown hosts and untrusted origins in `src/backend/websocket_origin.py`
- PostgreSQL, the engine and the Jupyter and plugin services

Provides:
- The FastAPI app with every router, `/healthz`, and the static web app mounted last
- A refusal of every HTTP request and WebSocket with an unknown `Host`, and of every HTTP request with an untrusted `Origin`, so a new route is covered without opting in
- HTTP statuses for errors of the architecture store, storage conflicts and unavailable services

Invariants:
- Production refuses to start when `is_cors_unsafe_for_production` holds: the allowed origins must be exact, never `*`
- Credentials and private-network access are allowed only with an exact origin list, never with `*`
- The transfer middleware stays inside CORS, so that 304 and gzipped answers carry the CORS headers
- The host and origin checks stay inside CORS: CORS answers preflights before them and adds its headers to a refusal
- The UI mount stays after every router, since it takes every path left
- A preview's backend does not start the preview cleanup, the app slot upkeep, the periodic usage refresh, the exchange with other hosts or due factory plans
- The malloc limits are set before the worker's threads start

Facts:
- The periodic jobs and the environments each runs in are listed in one function here; shutdown cancels all of them with one call
- The exchange of settings and logins with other hosts runs in production alone; following their usage runs in development too
- The start of due plans is off in a preview because it acts on the user's real repositories
- The session sweep runs in every configuration; workspace follow-ups run in a preview only for its own threads
- glibc's malloc is limited by a call in the worker, not by `MALLOC_*` variables, because the programs the backend starts would inherit those
- The default thread pool is widened to 64: streaming chats and editor sessions hold threads for long and starved short calls
- At start it stops child processes that a crashed earlier backend left running
- A storage conflict answers 412: the client must reload and retry

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/http_plumbing.py`](http_plumbing.py.md)
- [`src/backend/routes/architecture.py`](routes/architecture.py.md)
- [`src/backend/routes/assets.py`](routes/assets.py.md)
- [`src/backend/routes/canvases.py`](routes/canvases.py.md)
- [`src/backend/routes/chat.py`](routes/chat.py.md)
- [`src/backend/routes/config.py`](routes/config.py.md)
- [`src/backend/routes/decisions.py`](routes/decisions.py.md)
- [`src/backend/routes/deploy.py`](routes/deploy.py.md)
- [`src/backend/routes/dictation.py`](routes/dictation.py.md)
- [`src/backend/routes/documents.py`](routes/documents.py.md)
- [`src/backend/routes/factory.py`](routes/factory.py.md)
- [`src/backend/routes/factory_preview.py`](routes/factory_preview.py.md)
- [`src/backend/routes/file_attach.py`](routes/file_attach.py.md)
- [`src/backend/routes/file_git.py`](routes/file_git.py.md)
- [`src/backend/routes/file_roots.py`](routes/file_roots.py.md)
- [`src/backend/routes/file_watch.py`](routes/file_watch.py.md)
- [`src/backend/routes/files.py`](routes/files.py.md)
- [`src/backend/routes/fileviewer.py`](routes/fileviewer.py.md)
- [`src/backend/routes/histories.py`](routes/histories.py.md)
- [`src/backend/routes/jupyter.py`](routes/jupyter.py.md)
- [`src/backend/routes/latex.py`](routes/latex.py.md)
- [`src/backend/routes/machines.py`](routes/machines.py.md)
- [`src/backend/routes/models.py`](routes/models.py.md)
- [`src/backend/routes/neovim.py`](routes/neovim.py.md)
- [`src/backend/routes/ocr.py`](routes/ocr.py.md)
- [`src/backend/routes/pi.py`](routes/pi.py.md)
- [`src/backend/routes/plugins.py`](routes/plugins.py.md)
- [`src/backend/routes/projects.py`](routes/projects.py.md)
- [`src/backend/routes/repo_map.py`](routes/repo_map.py.md)
- [`src/backend/routes/share_links.py`](routes/share_links.py.md)
- [`src/backend/routes/sync.py`](routes/sync.py.md)
- [`src/backend/routes/terminal.py`](routes/terminal.py.md)
- [`src/backend/routes/theme.py`](routes/theme.py.md)
- [`src/backend/routes/thread_workspace.py`](routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](routes/tool_server.py.md)
- [`src/backend/routes/upstream.py`](routes/upstream.py.md)
- [`src/backend/routes/workbench.py`](routes/workbench.py.md)
- [`src/backend/sync.py`](sync.py.md)
- [`src/backend/ui.py`](ui.py.md)
- [`src/backend/websocket_origin.py`](websocket_origin.py.md)
- [`src/config.py`](../config.py.md)
- [`src/lib/architecture_workspace.py`](../lib/architecture_workspace.py.md)
- [`src/lib/background.py`](../lib/background.py.md)
- [`src/lib/c4_service.py`](../lib/c4_service.py.md)
- [`src/lib/data_store.py`](../lib/data_store.py.md)
- [`src/lib/db_schema.py`](../lib/db_schema.py.md)
- [`src/lib/engine.py`](../lib/engine.py.md)
- [`src/lib/extract_queue.py`](../lib/extract_queue.py.md)
- [`src/lib/factory_sessions.py`](../lib/factory_sessions.py.md)
- [`src/lib/jupyter_service.py`](../lib/jupyter_service.py.md)
- [`src/lib/login_sync.py`](../lib/login_sync.py.md)
- [`src/lib/mineru.py`](../lib/mineru.py.md)
- [`src/lib/ollama_models.py`](../lib/ollama_models.py.md)
- [`src/lib/plan_starts.py`](../lib/plan_starts.py.md)
- [`src/lib/plugin_service.py`](../lib/plugin_service.py.md)
- [`src/lib/postgres_pool.py`](../lib/postgres_pool.py.md)
- [`src/lib/preview_cleanup.py`](../lib/preview_cleanup.py.md)
- [`src/lib/process_owner.py`](../lib/process_owner.py.md)
- [`src/lib/repository_index.py`](../lib/repository_index.py.md)
- [`src/lib/settings_sync.py`](../lib/settings_sync.py.md)
- [`src/lib/upstream.py`](../lib/upstream.py.md)
- [`src/lib/usage_report.py`](../lib/usage_report.py.md)
- [`src/lib/usage_sync.py`](../lib/usage_sync.py.md)
- [`src/lib/workspace_follow_ups.py`](../lib/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEFAULT_EXECUTOR_WORKERS`](#interface-DEFAULT_EXECUTOR_WORKERS) | constant | ×0 | ×0 |  | `src/backend/server.py:102` |
| [`MALLOC_ARENAS`](#interface-MALLOC_ARENAS) | constant | ×0 | ×0 |  | `src/backend/server.py:116` |
| [`MALLOC_TRIM_THRESHOLD_BYTES`](#interface-MALLOC_TRIM_THRESHOLD_BYTES) | constant | ×0 | ×0 |  | `src/backend/server.py:117` |
| [`M_ARENA_MAX`](#interface-M_ARENA_MAX) | constant | ×0 | ×0 |  | `src/backend/server.py:114` |
| [`M_TRIM_THRESHOLD`](#interface-M_TRIM_THRESHOLD) | constant | ×0 | ×0 |  | `src/backend/server.py:113` |
| [`app`](#interface-app) | constant | ×0 | ×0 |  | `src/backend/server.py:187` |
| [`healthz`](#interface-healthz) | function | ×0 | ×0 |  | `src/backend/server.py:220-221` |
| [`lifespan`](#interface-lifespan) | function | ×0 | ×0 |  | `src/backend/server.py:155-183` |
| [`limit_retained_memory`](#interface-limit_retained_memory) | function | ×0 | ×0 | Make glibc return memory freed after large answers instead of keeping it in an arena per thread. | `src/backend/server.py:120-130` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/server.py:92` |
| [`start_background_jobs`](#interface-start_background_jobs) | function | ×0 | ×0 | Start the periodic jobs this backend runs, beside what it does for requests. | `src/backend/server.py:133-151` |
| [`widen_default_executor`](#interface-widen_default_executor) | function | ×0 | ×0 | Give the running loop a default executor that long-lived blocking work cannot exhaust. | `src/backend/server.py:105-109` |

<a id="interface-DEFAULT_EXECUTOR_WORKERS"></a>

**`DEFAULT_EXECUTOR_WORKERS`** · `src/backend/server.py:102` · constant · ×0 files · ×0 uses

```python
DEFAULT_EXECUTOR_WORKERS
```

<a id="interface-MALLOC_ARENAS"></a>

**`MALLOC_ARENAS`** · `src/backend/server.py:116` · constant · ×0 files · ×0 uses

```python
MALLOC_ARENAS
```

<a id="interface-MALLOC_TRIM_THRESHOLD_BYTES"></a>

**`MALLOC_TRIM_THRESHOLD_BYTES`** · `src/backend/server.py:117` · constant · ×0 files · ×0 uses

```python
MALLOC_TRIM_THRESHOLD_BYTES
```

<a id="interface-M_ARENA_MAX"></a>

**`M_ARENA_MAX`** · `src/backend/server.py:114` · constant · ×0 files · ×0 uses

```python
M_ARENA_MAX
```

<a id="interface-M_TRIM_THRESHOLD"></a>

**`M_TRIM_THRESHOLD`** · `src/backend/server.py:113` · constant · ×0 files · ×0 uses

```python
M_TRIM_THRESHOLD
```

<a id="interface-app"></a>

**`app`** · `src/backend/server.py:187` · constant · ×0 files · ×0 uses

```python
app
```

<a id="interface-healthz"></a>

**`healthz`** · `src/backend/server.py:220-221` · function · ×0 files · ×0 uses

```python
async def healthz() -> dict[str, str]
```

<a id="interface-lifespan"></a>

**`lifespan`** · `src/backend/server.py:155-183` · function · ×0 files · ×0 uses

```python
async def lifespan(_app: FastAPI) -> AsyncIterator[None]
```

<a id="interface-limit_retained_memory"></a>

**`limit_retained_memory`** · `src/backend/server.py:120-130` · function · ×0 files · ×0 uses

```python
def limit_retained_memory() -> None
```

Make glibc return memory freed after large answers instead of keeping it in an arena per thread.

Set by call, not by `MALLOC_*` variables: those would reach every program the backend starts.

<a id="interface-log"></a>

**`log`** · `src/backend/server.py:92` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start_background_jobs"></a>

**`start_background_jobs`** · `src/backend/server.py:133-151` · function · ×0 files · ×0 uses

```python
def start_background_jobs() -> BackgroundJobs
```

Start the periodic jobs this backend runs, beside what it does for requests.

<a id="interface-widen_default_executor"></a>

**`widen_default_executor`** · `src/backend/server.py:105-109` · function · ×0 files · ×0 uses

```python
def widen_default_executor() -> None
```

Give the running loop a default executor that long-lived blocking work cannot exhaust.
