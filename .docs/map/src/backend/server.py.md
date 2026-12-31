# `src/backend/server.py`

The backend application: puts together all routes, browser access rules, background services and the built web app.
Entry: Backend app

The frontend's requests enter here, in production also those for its static files. At start it brings the database schema up to date and starts the background work, such as change notifications, document extraction, scheduled tasks and the adoption of terminal sessions; at shutdown it stops them again.

Consumes:
- Backend settings, above all the allowed browser origins and whether this backend runs in production, development or a preview
- The checks for unknown hosts and untrusted origins in `src/backend/websocket_origin.py`
- PostgreSQL, the engine and the Jupyter and plugin services
- The recording middleware, event loop watch, compaction job and factory figures export job of `src/backend/request_records.py`, and the machine sampling job of `src/backend/machine_samples.py`

Provides:
- The FastAPI app with every router, `/healthz`, and the static web app mounted last
- A refusal of every HTTP request and WebSocket with an unknown `Host`, and of every HTTP request with an untrusted `Origin`
- HTTP statuses for errors of the architecture store, stale revisions (412), taken names (409) and unavailable services

Invariants:
- Production refuses to start when the allowed origins are not exact
- Credentials and private-network access are allowed only with an exact origin list, never with `*`
- The transfer, host and origin middlewares stay inside CORS; the recording middleware is added last, so it is the outermost
- The UI mount stays after every router, since it takes every path left
- A preview's backend starts no preview cleanup, app slot upkeep, spare threads, plan starts, mounted repository registration, usage refresh, performance compaction, factory figures export, machine sampling or exchange with other hosts, and fires no due scheduled task
- The malloc limits are set before the worker's threads start
- Performance recording starts before any child process: its start takes its variable out of the environment children inherit
- The start builds the routes of included routers before serving, so no request builds them on the event loop (`tests/test_server_lifespan.py`)

Facts:
- The periodic jobs and the environments each runs in are listed in `start_background_jobs`
- Routes are built in a thread while the database upgrade runs, and awaited before the background jobs start
- At the end of the start a full garbage collection runs, then `gc.freeze` keeps the objects living as long as the process out of later collections, which stop every thread; collecting first keeps the start's garbage from being frozen for good
- The default thread pool is widened to 64 because a kernel start can hold one of its threads for minutes, and git on a large repository as long as it takes
- glibc's malloc is limited by a call, not by `MALLOC_*` variables, because the programs the backend starts would inherit those

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/http_plumbing.py`](http_plumbing.py.md)
- [`src/backend/machine_samples.py`](machine_samples.py.md)
- [`src/backend/request_records.py`](request_records.py.md)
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
- [`src/backend/routes/library.py`](routes/library.py.md)
- [`src/backend/routes/logins.py`](routes/logins.py.md)
- [`src/backend/routes/machines.py`](routes/machines.py.md)
- [`src/backend/routes/models.py`](routes/models.py.md)
- [`src/backend/routes/neovim.py`](routes/neovim.py.md)
- [`src/backend/routes/ocr.py`](routes/ocr.py.md)
- [`src/backend/routes/perf.py`](routes/perf.py.md)
- [`src/backend/routes/pi.py`](routes/pi.py.md)
- [`src/backend/routes/plugins.py`](routes/plugins.py.md)
- [`src/backend/routes/projects.py`](routes/projects.py.md)
- [`src/backend/routes/repo_map.py`](routes/repo_map.py.md)
- [`src/backend/routes/scheduled_tasks.py`](routes/scheduled_tasks.py.md)
- [`src/backend/routes/share_links.py`](routes/share_links.py.md)
- [`src/backend/routes/sync.py`](routes/sync.py.md)
- [`src/backend/routes/terminal.py`](routes/terminal.py.md)
- [`src/backend/routes/theme.py`](routes/theme.py.md)
- [`src/backend/routes/thread_workspace.py`](routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](routes/tool_server.py.md)
- [`src/backend/routes/upstream.py`](routes/upstream.py.md)
- [`src/backend/routes/vault_access.py`](routes/vault_access.py.md)
- [`src/backend/routes/workbench.py`](routes/workbench.py.md)
- [`src/backend/sync.py`](sync.py.md)
- [`src/backend/ui.py`](ui.py.md)
- [`src/backend/websocket_origin.py`](websocket_origin.py.md)
- [`src/config.py`](../config.py.md)
- [`src/lib/content/architecture_workspace.py`](../lib/content/architecture_workspace.py.md)
- [`src/lib/content/c4_service.py`](../lib/content/c4_service.py.md)
- [`src/lib/content/extract_queue.py`](../lib/content/extract_queue.py.md)
- [`src/lib/factory_client/mounted_repositories.py`](../lib/factory_client/mounted_repositories.py.md)
- [`src/lib/factory_client/plan_starts.py`](../lib/factory_client/plan_starts.py.md)
- [`src/lib/foundation/background.py`](../lib/foundation/background.py.md)
- [`src/lib/foundation/heavy_jobs.py`](../lib/foundation/heavy_jobs.py.md)
- [`src/lib/foundation/perf.py`](../lib/foundation/perf.py.md)
- [`src/lib/foundation/process_owner.py`](../lib/foundation/process_owner.py.md)
- [`src/lib/foundation/upstream.py`](../lib/foundation/upstream.py.md)
- [`src/lib/host_files/file_roots_repository.py`](../lib/host_files/file_roots_repository.py.md)
- [`src/lib/host_programs/jupyter_service.py`](../lib/host_programs/jupyter_service.py.md)
- [`src/lib/host_programs/plugin_service.py`](../lib/host_programs/plugin_service.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../lib/machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/claude_api_keys.py`](../lib/machine_sync/claude_api_keys.py.md)
- [`src/lib/machine_sync/login_sync.py`](../lib/machine_sync/login_sync.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../lib/machine_sync/settings_sync.py.md)
- [`src/lib/machine_sync/usage_sync.py`](../lib/machine_sync/usage_sync.py.md)
- [`src/lib/machine_sync/vault_access.py`](../lib/machine_sync/vault_access.py.md)
- [`src/lib/model_access/ollama_models.py`](../lib/model_access/ollama_models.py.md)
- [`src/lib/model_access/usage_report.py`](../lib/model_access/usage_report.py.md)
- [`src/lib/previews/preview_cleanup.py`](../lib/previews/preview_cleanup.py.md)
- [`src/lib/storage/data_store.py`](../lib/storage/data_store.py.md)
- [`src/lib/storage/db_schema.py`](../lib/storage/db_schema.py.md)
- [`src/lib/storage/postgres_pool.py`](../lib/storage/postgres_pool.py.md)
- [`src/lib/threads/child_sessions.py`](../lib/threads/child_sessions.py.md)
- [`src/lib/threads/engine.py`](../lib/threads/engine.py.md)
- [`src/lib/threads/factory_sessions.py`](../lib/threads/factory_sessions.py.md)
- [`src/lib/threads/limit_resumes.py`](../lib/threads/limit_resumes.py.md)
- [`src/lib/threads/repository_index.py`](../lib/threads/repository_index.py.md)
- [`src/lib/threads/spare_threads.py`](../lib/threads/spare_threads.py.md)
- [`src/lib/threads/task_scheduler.py`](../lib/threads/task_scheduler.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../lib/threads/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHROME_LONGEST_PREFLIGHT_CACHE_SECONDS`](#interface-CHROME_LONGEST_PREFLIGHT_CACHE_SECONDS) | constant | ×0 | ×0 |  | `src/backend/server.py:223` |
| [`DEFAULT_EXECUTOR_WORKERS`](#interface-DEFAULT_EXECUTOR_WORKERS) | constant | ×0 | ×0 |  | `src/backend/server.py:107` |
| [`MALLOC_ARENAS`](#interface-MALLOC_ARENAS) | constant | ×0 | ×0 |  | `src/backend/server.py:121` |
| [`MALLOC_TRIM_THRESHOLD_BYTES`](#interface-MALLOC_TRIM_THRESHOLD_BYTES) | constant | ×0 | ×0 |  | `src/backend/server.py:122` |
| [`MOUNT_REGISTRATION_RETRY_SECONDS`](#interface-MOUNT_REGISTRATION_RETRY_SECONDS) | constant | ×0 | ×0 |  | `src/backend/server.py:136` |
| [`M_ARENA_MAX`](#interface-M_ARENA_MAX) | constant | ×0 | ×0 |  | `src/backend/server.py:119` |
| [`M_TRIM_THRESHOLD`](#interface-M_TRIM_THRESHOLD) | constant | ×0 | ×0 |  | `src/backend/server.py:118` |
| [`app`](#interface-app) | constant | ×0 | ×0 |  | `src/backend/server.py:226` |
| [`build_routes`](#interface-build_routes) | function | ×0 | ×0 | Build the routes of included routers, which FastAPI otherwise does on the event loop at the first request. | `src/backend/server.py:178-181` |
| [`healthz`](#interface-healthz) | function | ×0 | ×0 |  | `src/backend/server.py:253-254` |
| [`lifespan`](#interface-lifespan) | function | ×0 | ×0 |  | `src/backend/server.py:185-220` |
| [`limit_retained_memory`](#interface-limit_retained_memory) | function | ×0 | ×0 | Make glibc return freed memory to the system. Takes effect for threads started afterwards. | `src/backend/server.py:125-133` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/server.py:99` |
| [`start_background_jobs`](#interface-start_background_jobs) | function | ×0 | ×0 | Start the background jobs that belong to this environment: production, development or a preview. | `src/backend/server.py:145-175` |
| [`widen_default_executor`](#interface-widen_default_executor) | function | ×0 | ×0 | Let the running loop answer short `asyncio.to_thread` calls while long ones run. | `src/backend/server.py:110-114` |

<a id="interface-CHROME_LONGEST_PREFLIGHT_CACHE_SECONDS"></a>

**`CHROME_LONGEST_PREFLIGHT_CACHE_SECONDS`** · `src/backend/server.py:223` · constant · ×0 files · ×0 uses

```python
CHROME_LONGEST_PREFLIGHT_CACHE_SECONDS
```

<a id="interface-DEFAULT_EXECUTOR_WORKERS"></a>

**`DEFAULT_EXECUTOR_WORKERS`** · `src/backend/server.py:107` · constant · ×0 files · ×0 uses

```python
DEFAULT_EXECUTOR_WORKERS
```

<a id="interface-MALLOC_ARENAS"></a>

**`MALLOC_ARENAS`** · `src/backend/server.py:121` · constant · ×0 files · ×0 uses

```python
MALLOC_ARENAS
```

<a id="interface-MALLOC_TRIM_THRESHOLD_BYTES"></a>

**`MALLOC_TRIM_THRESHOLD_BYTES`** · `src/backend/server.py:122` · constant · ×0 files · ×0 uses

```python
MALLOC_TRIM_THRESHOLD_BYTES
```

<a id="interface-MOUNT_REGISTRATION_RETRY_SECONDS"></a>

**`MOUNT_REGISTRATION_RETRY_SECONDS`** · `src/backend/server.py:136` · constant · ×0 files · ×0 uses

```python
MOUNT_REGISTRATION_RETRY_SECONDS
```

<a id="interface-M_ARENA_MAX"></a>

**`M_ARENA_MAX`** · `src/backend/server.py:119` · constant · ×0 files · ×0 uses

```python
M_ARENA_MAX
```

<a id="interface-M_TRIM_THRESHOLD"></a>

**`M_TRIM_THRESHOLD`** · `src/backend/server.py:118` · constant · ×0 files · ×0 uses

```python
M_TRIM_THRESHOLD
```

<a id="interface-app"></a>

**`app`** · `src/backend/server.py:226` · constant · ×0 files · ×0 uses

```python
app
```

<a id="interface-build_routes"></a>

**`build_routes`** · `src/backend/server.py:178-181` · function · ×0 files · ×0 uses

```python
def build_routes(served_app: FastAPI) -> None
```

Build the routes of included routers, which FastAPI otherwise does on the event loop at the first request.

<a id="interface-healthz"></a>

**`healthz`** · `src/backend/server.py:253-254` · function · ×0 files · ×0 uses

```python
async def healthz() -> dict[str, str]
```

<a id="interface-lifespan"></a>

**`lifespan`** · `src/backend/server.py:185-220` · function · ×0 files · ×0 uses

```python
async def lifespan(served_app: FastAPI) -> AsyncIterator[None]
```

<a id="interface-limit_retained_memory"></a>

**`limit_retained_memory`** · `src/backend/server.py:125-133` · function · ×0 files · ×0 uses

```python
def limit_retained_memory() -> None
```

Make glibc return freed memory to the system. Takes effect for threads started afterwards.

<a id="interface-log"></a>

**`log`** · `src/backend/server.py:99` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start_background_jobs"></a>

**`start_background_jobs`** · `src/backend/server.py:145-175` · function · ×0 files · ×0 uses

```python
def start_background_jobs() -> BackgroundJobs
```

Start the background jobs that belong to this environment: production, development or a preview.

<a id="interface-widen_default_executor"></a>

**`widen_default_executor`** · `src/backend/server.py:110-114` · function · ×0 files · ×0 uses

```python
def widen_default_executor() -> None
```

Let the running loop answer short `asyncio.to_thread` calls while long ones run.
