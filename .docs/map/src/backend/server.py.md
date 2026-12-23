# `src/backend/server.py`

Assembles the FastAPI backend: middleware, routers and the lifespan that starts its background tasks.

Every uvicorn worker runs the whole lifespan, so per-process tasks (engine thread directory, usage report, change broker, repository sweep, ollama sync, session sweep, preview cleanup, workspace follow-ups) run in every worker. The preview cleanup drops the live previews of ended factory workspaces; a preview's own backend does not run it. The workspace follow-ups carry on what a click on Review or Merge started; a preview runs them for its own threads only.

Consumes:
- lib.engine.start_directory/stop_directory
- lib.factory_sessions.start/stop, handed threads.announce_changed
- lib.preview_cleanup.start/stop
- lib.workspace_follow_ups.start/stop, handed backend.routes.deps.is_foreign_thread
- config.is_preview
- backend.routes.* routers, among them thread_workspace (a thread's factory workspace and preview)

Provides:
- app, lifespan, healthz

Invariants:
- engine.start_directory() runs unconditionally in each worker's lifespan (an in-memory thread summary directory per process)
- factory_sessions.start and workspace_follow_ups.start run in every configuration, preview_cleanup.start in every one but a preview's backend
- Every router is mounted in the one include_router loop; a new route family is added there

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
- [`src/backend/routes/deps.py`](routes/deps.py.md)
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
- [`src/backend/routes/models.py`](routes/models.py.md)
- [`src/backend/routes/neovim.py`](routes/neovim.py.md)
- [`src/backend/routes/ocr.py`](routes/ocr.py.md)
- [`src/backend/routes/pi.py`](routes/pi.py.md)
- [`src/backend/routes/plugins.py`](routes/plugins.py.md)
- [`src/backend/routes/projects.py`](routes/projects.py.md)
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
- [`src/config.py`](../config.py.md)
- [`src/lib/architecture_workspace.py`](../lib/architecture_workspace.py.md)
- [`src/lib/c4_service.py`](../lib/c4_service.py.md)
- [`src/lib/data_store.py`](../lib/data_store.py.md)
- [`src/lib/db_schema.py`](../lib/db_schema.py.md)
- [`src/lib/engine.py`](../lib/engine.py.md)
- [`src/lib/extract_queue.py`](../lib/extract_queue.py.md)
- [`src/lib/factory_sessions.py`](../lib/factory_sessions.py.md)
- [`src/lib/jupyter_service.py`](../lib/jupyter_service.py.md)
- [`src/lib/mineru.py`](../lib/mineru.py.md)
- [`src/lib/ollama_models.py`](../lib/ollama_models.py.md)
- [`src/lib/plugin_service.py`](../lib/plugin_service.py.md)
- [`src/lib/postgres_pool.py`](../lib/postgres_pool.py.md)
- [`src/lib/preview_cleanup.py`](../lib/preview_cleanup.py.md)
- [`src/lib/process_owner.py`](../lib/process_owner.py.md)
- [`src/lib/repository_index.py`](../lib/repository_index.py.md)
- [`src/lib/upstream.py`](../lib/upstream.py.md)
- [`src/lib/usage_report.py`](../lib/usage_report.py.md)
- [`src/lib/workspace_follow_ups.py`](../lib/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEFAULT_EXECUTOR_WORKERS`](#interface-DEFAULT_EXECUTOR_WORKERS) | constant | ×0 | ×0 |  | `src/backend/server.py:94` |
| [`app`](#interface-app) | constant | ×0 | ×0 |  | `src/backend/server.py:142` |
| [`healthz`](#interface-healthz) | function | ×0 | ×0 |  | `src/backend/server.py:170-171` |
| [`lifespan`](#interface-lifespan) | function | ×0 | ×0 |  | `src/backend/server.py:105-139` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/server.py:84` |
| [`widen_default_executor`](#interface-widen_default_executor) | function | ×0 | ×0 | Give the running loop a default executor that long-lived blocking work cannot exhaust. | `src/backend/server.py:97-101` |

<a id="interface-DEFAULT_EXECUTOR_WORKERS"></a>

**`DEFAULT_EXECUTOR_WORKERS`** · `src/backend/server.py:94` · constant · ×0 files · ×0 uses

```python
DEFAULT_EXECUTOR_WORKERS
```

<a id="interface-app"></a>

**`app`** · `src/backend/server.py:142` · constant · ×0 files · ×0 uses

```python
app
```

<a id="interface-healthz"></a>

**`healthz`** · `src/backend/server.py:170-171` · function · ×0 files · ×0 uses

```python
async def healthz() -> dict[str, str]
```

<a id="interface-lifespan"></a>

**`lifespan`** · `src/backend/server.py:105-139` · function · ×0 files · ×0 uses

```python
async def lifespan(_app: FastAPI) -> AsyncIterator[None]
```

<a id="interface-log"></a>

**`log`** · `src/backend/server.py:84` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-widen_default_executor"></a>

**`widen_default_executor`** · `src/backend/server.py:97-101` · function · ×0 files · ×0 uses

```python
def widen_default_executor() -> None
```

Give the running loop a default executor that long-lived blocking work cannot exhaust.
