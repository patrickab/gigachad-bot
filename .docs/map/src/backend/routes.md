# `src/backend/routes`

The backend's web API: HTTP, live-stream and WebSocket addresses the app calls, one file per topic.

Through these routes the browser works with stored data, host files, agent threads and the agent factory; one file serves genai-host, the service that runs the agents, instead of people. Routes translate requests and errors, while most rules and storage belong to the backend's libraries and to the services behind them.

Most routes get what they need from `deps.py`: stores limited to the requesting user and the access checks on threads and files. Areas that run code on the host, such as terminals, notebooks, plugins and the factory, also need a login with host access. The route then calls a library or service and usually answers in a declared shape, from which the frontend's API types are generated; streams, file bytes and several untyped answers are exceptions. When a service the backend depends on fails, routes let the error escape and `upstream.py` turns it into an HTTP answer.

## Boundaries

- Shapes used by several route files live in `schemas.py`, shared dependencies in `deps.py`; route files import only helpers from one another, such as the mapping of factory refusals in `factory.py`
- A route that changes a thread or its workspace must list the guard in `deps.py` that keeps a preview copy of the app off the real app's threads; secret answers and widget errors in `threads.py` do not pass it
- Handlers that block on the database or disk are plain functions or move the call to a thread, else they stall other requests

## Where to change

- Change who may reach a thread, a file or a user's stored data: `src/backend/routes/deps.py`
- Give agents' tools something only the backend has: `src/backend/routes/tool_server.py`
- Change what guests can do through a share link: `src/backend/routes/canvases.py`, `src/backend/routes/share_links.py`
- Change how agent factory refusals reach the browser: `src/backend/routes/factory.py`
- Change how files on the host are opened, attached or watched: `src/backend/routes/file_attach.py`, `src/backend/routes/file_roots.py`, `src/backend/routes/file_watch.py`, `src/backend/routes/fileviewer.py`
- Change how stored files are revalidated or sent in byte ranges: `src/backend/routes/fileviewer.py`

## Parent

- [`src/backend/`](../backend.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`__init__.py`](routes/__init__.py.md)                 | Empty package marker that makes the route modules importable as backend.routes. |
| [`architecture.py`](routes/architecture.py.md)         | HTTP API to read and edit a project's software architecture diagrams, written in the LikeC4 language. |
| [`assets.py`](routes/assets.py.md)                     | Serves the bytes of a user's stored binary files, such as images, by their storage path. |
| [`canvases.py`](routes/canvases.py.md)                 | HTTP and live-stream API for collaborative canvases: submit edits, read a snapshot, follow new edits. |
| [`chat.py`](routes/chat.py.md)                         | Streams one reply of the app's plain model chat, with or without the built-in tools. |
| [`config.py`](routes/config.py.md)                     | Tells the browser its model defaults and allowed host features, and reads or changes the user's settings. |
| [`decisions.py`](routes/decisions.py.md)               | HTTP API for questions agents ask the user and for decisions agents took on the user's behalf. |
| [`deploy.py`](routes/deploy.py.md)                     | Lets a login with host access redeploy the running app from the browser. |
| [`deps.py`](routes/deps.py.md)                         | Shared building blocks of the routes: per-user stores and services, and the access checks on threads and files. |
| [`dictation.py`](routes/dictation.py.md)               | Turns a voice recording from the browser into text, using the speech tool installed on the backend host. |
| [`documents.py`](routes/documents.py.md)               | HTTP API for the documents of projects and for loose notes: list, write, upload, move, rename and remove. |
| [`factory.py`](routes/factory.py.md)                   | HTTP access to the agent factory, which runs coding agents in the background: actions, task diffs, images, changes. |
| [`factory_preview.py`](routes/factory_preview.py.md)   | Starts, reads and stops a running preview of a factory task's code, so its changes can be tried before merging. |
| [`file_attach.py`](routes/file_attach.py.md)           | Attaches files from mounted host folders to chats and projects as live references, without copying them. |
| [`file_git.py`](routes/file_git.py.md)                 | Git API for mounted folders: changed files and their diffs, and creating or removing worktrees of a clone. |
| [`file_roots.py`](routes/file_roots.py.md)             | HTTP API for the host folders a user mounts into the app: mount, clone, browse, list, read and write files. |
| [`file_watch.py`](routes/file_watch.py.md)             | WebSocket that tells the browser when files or folders it has open change on disk. |
| [`files.py`](routes/files.py.md)                       | HTTP API for files uploaded into a chat: store one, parse them for the model, delete one. |
| [`fileviewer.py`](routes/fileviewer.py.md)             | Serves any file the app can preview, as text or raw bytes, and finds the canvas with a PDF's annotations. |
| [`histories.py`](routes/histories.py.md)               | HTTP API for a user's saved chats: list, search, load, save, move, branch, merge and delete. |
| [`jupyter.py`](routes/jupyter.py.md)                   | Lets the browser run notebooks: starts and stops a notebook's kernel and relays traffic to the Jupyter server. |
| [`latex.py`](routes/latex.py.md)                       | HTTP API for LaTeX work: build a PDF, jump between source and PDF, find project roots, offer slide templates. |
| [`models.py`](routes/models.py.md)                     | HTTP API for choosing models and prompts: model catalog, default models, provider usage limits and saved prompts. |
| [`neovim.py`](routes/neovim.py.md)                     | WebSocket that runs a real Neovim on the host as an editor in the browser, one process per connection. |
| [`ocr.py`](routes/ocr.py.md)                           | Streams the text and LaTeX formulas a vision model reads out of an image. |
| [`pi.py`](routes/pi.py.md)                             | Supporting HTTP API of the agent chat tab: start folders, file mentions, pasted videos, packages and user memory. |
| [`plugins.py`](routes/plugins.py.md)                   | HTTP and WebSocket API that lists projects' plugins, serves their pages and runs their actions. |
| [`projects.py`](routes/projects.py.md)                 | HTTP routes for projects: list, create, rename, archive and delete them, and edit their kanban cards and chat tabs. |
| [`repo_map.py`](routes/repo_map.py.md)                 | The repo-map explorer inside the app: a read-only proxy to the machine's explorer service (`repo-map-explorer.service`). |
| [`schemas.py`](routes/schemas.py.md)                   | Request and response shapes that several backend route files share: acknowledgements, chats, file listings and canvases. |
| [`share_links.py`](routes/share_links.py.md)           | HTTP routes for share links: owners create and revoke them, guests open the one shared file or canvas without a login. |
| [`sync.py`](routes/sync.py.md)                         | Live stream that tells a user's open devices which of their documents and other resources changed. |
| [`terminal.py`](routes/terminal.py.md)                 | WebSocket that runs a login shell on the host for the app's terminal tab, or shows a repository's agent processes. |
| [`theme.py`](routes/theme.py.md)                       | Serves the host's desktop color scheme as a stylesheet, so the web app matches the user's system theme. |
| [`thread_workspace.py`](routes/thread_workspace.py.md) | HTTP routes for an agent thread's own git worktree: its state, live preview, diff, rename, review and merge. |
| [`threads.py`](routes/threads.py.md)                   | The web app's API for agent chats: create, list, send to, fork and delete threads, and follow them live over a socket. |
| [`tool_server.py`](routes/tool_server.py.md)           | Internal API that gives agents' tools what only the backend has: secrets, widgets, plugins, thread settings and merging. |
| [`upstream.py`](routes/upstream.py.md)                 | Turns failures of the services the backend depends on into HTTP error answers, in one place for all routes. |
| [`workbench.py`](routes/workbench.py.md)               | HTTP routes of the workbench: open and create LaTeX, Markdown and PDF files on disk, each with its own agent chats. |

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
| [`is_foreign_thread`](routes/deps.py.md#interface-is_foreign_thread) | function | ×1 | ×1 | Whether this process is a preview that did not create the thread; an unreadable list makes every thread foreign. | `src/backend/routes/deps.py:123-134` |

**`UPSTREAM_ERRORS`** · `src/backend/routes/upstream.py:14` · constant · ×2 files · ×2 uses

```python
UPSTREAM_ERRORS
```

**`is_foreign_thread`** · `src/backend/routes/deps.py:123-134` · function · ×1 files · ×1 uses

```python
def is_foreign_thread(thread_id: str) -> bool
```

Whether this process is a preview that did not create the thread; an unreadable list makes every thread foreign.
