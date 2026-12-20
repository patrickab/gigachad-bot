# `src/backend/routes`

FastAPI routers of the backend: one file per route family, mounted by server.py under /api.

Most routes declare pydantic response models (schemas.py and per-file models), so app.openapi() describes them and the frontend's generated API types follow from it. Many handlers still return dicts and set the model through the decorator's response_model, because tests call them directly. Exceptions: SSE, file-byte, 204 and proxy routes (the Jupyter proxy is left out of the schema entirely), factory/call, and several untyped dict returns in routes such as projects, histories, models and prompts.

## Parent

- [`src/backend/`](../backend.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`__init__.py`](routes/__init__.py.md)               | ? |
| [`architecture.py`](routes/architecture.py.md)       | HTTP boundary for per-project LikeC4 architecture workspaces. |
| [`assets.py`](routes/assets.py.md)                   | Authenticated byte serving for stored assets, always scoped to the requesting user's store. |
| [`canvases.py`](routes/canvases.py.md)               | HTTP and SSE adapters for transactional collaborative canvas mutations. |
| [`chat.py`](routes/chat.py.md)                       | ? |
| [`config.py`](routes/config.py.md)                   | `/api/config`: the login's model defaults, preferences and host-only capabilities, plus the animated-background toggle. |
| [`decisions.py`](routes/decisions.py.md)             | `/api/decisions/*`: decision asks and "Decided for you" entries for logins with host access (contract… |
| [`deploy.py`](routes/deploy.py.md)                   | ? |
| [`deps.py`](routes/deps.py.md)                       | FastAPI dependencies shared by the routes: per-request user stores, services and access checks. |
| [`dictation.py`](routes/dictation.py.md)             | Dictation: a browser recording is transcribed by the host's voxtype, which uses the host's own (GPU) transcription… |
| [`documents.py`](routes/documents.py.md)             | Document routes for the file-tree document feature. |
| [`factory.py`](routes/factory.py.md)                 | `/api/factory/*`: the factory core's actions for logins with host access (`backend.identity.HOST_CAPABILITY`). |
| [`factory_preview.py`](routes/factory_preview.py.md) | `/api/factory/tasks/{id}/preview*`: start, read and stop the preview of a factory task, for logins with host access. |
| [`file_attach.py`](routes/file_attach.py.md)         | Attaching file-root files to chats and projects as live references. |
| [`file_git.py`](routes/file_git.py.md)               | Git views of file roots: working-tree diffs against HEAD, and the worktrees of a mounted clone. |
| [`file_roots.py`](routes/file_roots.py.md)           | File-root routes: mounts, their trees, host browsing, and reading and writing mounted files. The API owns every… |
| [`file_watch.py`](routes/file_watch.py.md)           | Live file change reports for signed-in logins: `WS /api/files/watch`. |
| [`files.py`](routes/files.py.md)                     | `/api/files`: a chat's uploads: store one, parse several for attachment, delete one with what was derived from it. |
| [`fileviewer.py`](routes/fileviewer.py.md)           | Generic file-viewer routes backing the reusable ``FileViewer`` primitive. |
| [`histories.py`](routes/histories.py.md)             | Chat history routes: list, search, load, save, move, branch, merge and delete chats of the login. |
| [`jupyter.py`](routes/jupyter.py.md)                 | Jupyter notebooks for logins with host access (`backend.identity.HOST_CAPABILITY`), kernels run as the host user. |
| [`latex.py`](routes/latex.py.md)                     | LaTeX builds and tex projects (a folder holding a root `.tex` file), for logins with host access. |
| [`learn.py`](routes/learn.py.md)                     | ? |
| [`memory.py`](routes/memory.py.md)                   | The memory window's REST surface: list, read and change the login's memory-store root through `memory_store.store`. |
| [`models.py`](routes/models.py.md)                   | Model catalog, model settings, provider usage and prompt routes. |
| [`neovim.py`](routes/neovim.py.md)                   | Neovim terminal sessions for logins with host access (`backend.identity.HOST_CAPABILITY`). |
| [`ocr.py`](routes/ocr.py.md)                         | ? |
| [`pi.py`](routes/pi.py.md)                           | `/api/pi/*`: what the thread-based Pi tab needs besides threads, for logins with host access… |
| [`projects.py`](routes/projects.py.md)               | Project routes: the catalog, a project's kanban cards and its chat tabs. |
| [`schemas.py`](routes/schemas.py.md)                 | Request and response models shared across routes. |
| [`share_links.py`](routes/share_links.py.md)         | Share links over HTTP (`lib.share_links`). |
| [`sync.py`](routes/sync.py.md)                       | Server-sent delivery of the Postgres change log. |
| [`terminal.py`](routes/terminal.py.md)               | Shell terminal sessions for logins with host access (`backend.identity.HOST_CAPABILITY`). |
| [`theme.py`](routes/theme.py.md)                     | ? |
| [`threads.py`](routes/threads.py.md)                 | `/api/threads`: the browser's agent-thread routes and socket over `lib.engine` (contract threads-http-api). |
| [`tool_server.py`](routes/tool_server.py.md)         | `/api/internal/tools`: what pi-host's MCP tool server asks the backend for (contract gigachad-tool-server). |
| [`upstream.py`](routes/upstream.py.md)               | ? |
| [`workbench.py`](routes/workbench.py.md)             | Workbench files on disk (`lib.workbench`) and the chat sessions of each, for logins with host access. |

## Imports from

- [`src/`](../../src.md)
- [`src/backend/`](../backend.md)
- [`src/lib/`](../lib.md)
- [`src/lib/prompts/`](../lib/prompts.md)
- [`src/lib/workbench/`](../lib/workbench.md)

## Imported by

- [`src/backend/`](../backend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UPSTREAM_ERRORS`](routes/upstream.py.md#interface-UPSTREAM_ERRORS) | constant | ×2 | ×2 |  | `src/backend/routes/upstream.py:14` |

**`UPSTREAM_ERRORS`** · `src/backend/routes/upstream.py:14` · constant · ×2 files · ×2 uses

```python
UPSTREAM_ERRORS
```
