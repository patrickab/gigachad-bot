# `src/backend/routes`

The backend's web API: HTTP, live-stream and WebSocket addresses the app calls, one file per topic.

Through these routes the browser works with stored data, files on the host, agent threads (conversations with coding agents), the questions agents ask the user and the decisions they took on the user's behalf, tasks that run an agent at set times, sign-ins to services that need a login, which password manager entries agents may use, the store of installable agents, skills and connectors, and the agent factory, which runs coding agents in the background; it also hands in what the page measured for the performance records. Some callers are not the browser: `tool_server.py` serves genai-host, the service through which agent threads are started and get their tools, and the user's other hosts call routes that exchange settings, logins, Claude API keys and that password manager access. The routes check access and translate requests and errors; most rules and storage belong to the backend's libraries and the services behind them.

Most routes get stores limited to the requesting user, and the access checks on threads and files, from `deps.py`. Areas such as terminals, notebooks, plugins, the factory, sign-in and the store also need a login with host access; guests with a share link need no login and reach one resource. The route then calls a library or service and answers, while `sync.py` streams which stored resources changed, so that a device fetches the content again through the resource's own route. The state of threads' code workspaces is not pushed: the browser polls it, for many threads in one request that answers only what changed (`thread_workspace.py`). When a service behind the backend fails, `upstream.py` turns the error into an HTTP answer unless the route handles it itself, as the repository map proxy does, or the service's client library raises an error of its own, as for the diagram service, whose errors the app maps in `server.py`.

## Boundaries

- A new route file has no effect until the app mounts its router; this package registers none itself (`__init__.py`)
- Shapes used by several route files live in `schemas.py` and shared dependencies in `deps.py`; a few files also reuse helpers of a sibling, such as the canvas helpers for share links, the factory's refusal mapping and the setup of newly mounted folders
- `tool_server.py` accepts genai-host's bearer token as its only authentication, not a user's login (`tool_server.py`)
- A thread route takes its id from the path through `owned_thread` of `deps.py`, which keeps a preview copy of the app from changing the real app's threads with any method but GET; preview buttons, secret answers and widget errors take `ThreadOpenToPreviews` instead (`deps.py`, `threads.py`); the read-only batch of workspace states takes ids in its body and checks each one's owner itself (`thread_workspace.py`)
- The preview refusal goes by HTTP method, so a socket, a GET route that changes something or a route that gets a thread id another way, as in a scheduled task, is not covered by it (`deps.py`)
- Handlers that block on the database or disk are plain functions or move the call to a thread, else they stall other requests (`projects.py`, `documents.py`)
- The change streams and push sockets send a heartbeat through `backend/http_plumbing.py`, by which the page notices a connection that fell silent; a new long-lived one of this kind needs it too

## Where to change

- Change what guests can do through a share link: `src/backend/routes/canvases.py`, `src/backend/routes/share_links.py`
- Change how refusals of the agent factory reach the browser, also for decisions, previews and thread workspaces: `src/backend/routes/factory.py`
- Change how agents ask for a secret or show a widget, and how the user's answer gets back: `src/backend/routes/threads.py`, `src/backend/routes/tool_server.py`
- Change how stored files and images are revalidated or sent in byte ranges: `src/backend/routes/fileviewer.py`
- Change how a review or merge of an agent thread's work is started, by the user or by the agent: `src/backend/routes/thread_workspace.py`, `src/backend/routes/tool_server.py`

## Parent

- [`src/backend/`](../backend.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`__init__.py`](routes/__init__.py.md)                 | Empty package marker that makes the route modules importable as backend.routes. |
| [`architecture.py`](routes/architecture.py.md)         | HTTP API to read and edit a project's software architecture diagrams, written in the LikeC4 language. |
| [`assets.py`](routes/assets.py.md)                     | Serves the bytes of a user's stored binary files, such as images, by their storage path. |
| [`canvases.py`](routes/canvases.py.md)                 | HTTP and WebSocket API for collaborative canvases: submit edits, read a snapshot, follow new edits. |
| [`chat.py`](routes/chat.py.md)                         | Streams one reply of the app's plain model chat, with or without the built-in tools. |
| [`config.py`](routes/config.py.md)                     | Tells the browser its model defaults and allowed host features, and reads, changes and syncs the user's settings. |
| [`decisions.py`](routes/decisions.py.md)               | HTTP routes to list decisions taken on the owner's behalf and to overrule one. |
| [`deploy.py`](routes/deploy.py.md)                     | Lets a login with host access redeploy the running app from the browser. |
| [`deps.py`](routes/deps.py.md)                         | Shared building blocks of the routes: per-user stores and services, and the access checks on threads and files. |
| [`dictation.py`](routes/dictation.py.md)               | Turns a voice recording from the browser into text, using the speech tool installed on the backend host. |
| [`documents.py`](routes/documents.py.md)               | HTTP API for the documents of projects and for loose notes: list, write, upload, move, rename and remove. |
| [`factory.py`](routes/factory.py.md)                   | HTTP access to the agent factory, which runs coding agents in the background: actions, task diffs, images, changes. |
| [`factory_preview.py`](routes/factory_preview.py.md)   | Starts, reads and stops a running preview of a factory task's code, so its changes can be tried before merging. |
| [`file_attach.py`](routes/file_attach.py.md)           | Attaches files from mounted host folders to chats and projects, and stored project PDFs to chats, as live references. |
| [`file_git.py`](routes/file_git.py.md)                 | Git API for mounted folders: changed files and their diffs, and creating or removing worktrees of a clone. |
| [`file_roots.py`](routes/file_roots.py.md)             | HTTP API for the host folders a user mounts into the app: mount, clone, browse, list, read and write files. |
| [`file_watch.py`](routes/file_watch.py.md)             | WebSocket that tells the browser when files, folders or git checkouts it shows change on disk. |
| [`files.py`](routes/files.py.md)                       | HTTP API for files uploaded into a chat: store one, parse them for the model, delete one. |
| [`fileviewer.py`](routes/fileviewer.py.md)             | Serves any file the app can preview, as text or raw bytes, and finds the canvas with a PDF's annotations. |
| [`histories.py`](routes/histories.py.md)               | HTTP API for a user's saved chats: list, search, load, save, move, branch, merge and delete. |
| [`jupyter.py`](routes/jupyter.py.md)                   | Lets the browser run notebooks: starts and stops a notebook's kernel and relays traffic to the Jupyter server. |
| [`latex.py`](routes/latex.py.md)                       | HTTP API for LaTeX work: build a PDF, jump between source and PDF, find project roots, offer slide templates. |
| [`library.py`](routes/library.py.md)                   | HTTP API of the store of agents, skills and connectors, relayed from genai-host. |
| [`logins.py`](routes/logins.py.md)                     | HTTP API for signing in to and out of everything that needs a login, through genai-host. |
| [`machines.py`](routes/machines.py.md)                 | HTTP API of the user's machines and hosts: list and probe them for the UI, and answer what other hosts ask of this one. |
| [`models.py`](routes/models.py.md)                     | HTTP API for choosing models and prompts: model catalog, default models, provider usage limits and saved prompts. |
| [`neovim.py`](routes/neovim.py.md)                     | WebSocket that runs a real Neovim on the host as an editor in the browser, one process per connection. |
| [`ocr.py`](routes/ocr.py.md)                           | Streams the text and LaTeX formulas a vision model reads out of an image. |
| [`perf.py`](routes/perf.py.md)                         | HTTP route through which the web page adds its measurements to the performance records. |
| [`pi.py`](routes/pi.py.md)                             | Supporting HTTP API of the agent chat tab: start folders, file mentions, videos, packages, findings, memory and notes. |
| [`plugins.py`](routes/plugins.py.md)                   | HTTP and WebSocket API that lists projects' plugins, serves their pages and runs their actions. |
| [`projects.py`](routes/projects.py.md)                 | HTTP routes for projects: list, create, rename, archive and delete them, and edit their kanban cards and chat tabs. |
| [`repo_map.py`](routes/repo_map.py.md)                 | Shows the machine's repository map viewer inside the app, as a read-only proxy on the backend. |
| [`scheduled_tasks.py`](routes/scheduled_tasks.py.md)   | HTTP API to list, create, change, delete and run the user's scheduled agent tasks. |
| [`schemas.py`](routes/schemas.py.md)                   | Request and response shapes that several backend route files share: chats, file listings, mounted files and canvases. |
| [`share_links.py`](routes/share_links.py.md)           | HTTP routes for share links: owners create and revoke them, guests open the one shared file or canvas without a login. |
| [`sync.py`](routes/sync.py.md)                         | Live stream that tells a user's open devices which of their documents and other resources changed. |
| [`terminal.py`](routes/terminal.py.md)                 | WebSocket that runs a login shell on the host for the app's terminal, or shows an agent thread's running processes. |
| [`theme.py`](routes/theme.py.md)                       | Serves the host's desktop color scheme as a stylesheet, so the web app matches the user's system theme. |
| [`thread_workspace.py`](routes/thread_workspace.py.md) | HTTP routes for an agent thread's own git worktree: its state, live preview, diff, rename, review and merge. |
| [`threads.py`](routes/threads.py.md)                   | The web app's API for agent threads: create, list, send to, fork and delete them, and follow them over sockets. |
| [`tool_server.py`](routes/tool_server.py.md)           | Internal API giving genai-host what only the backend has: secrets, widgets, plugins, schedules, merging, logins. |
| [`upstream.py`](routes/upstream.py.md)                 | Turns failures of previews and of services the backend uses into HTTP errors, for routes that let them escape. |
| [`vault_access.py`](routes/vault_access.py.md)         | `/api/vault-access`: which secrets and passkeys of the owner's password managers agents may use. Host access only. |
| [`workbench.py`](routes/workbench.py.md)               | HTTP routes of the workbench: open LaTeX, Markdown and PDF files, create the first two, each with its own agent chats. |

## Imports from

- [`src/`](../../src.md)
- [`src/backend/`](../backend.md)
- [`src/lib/assistant/`](../lib/assistant.md)
- [`src/lib/content/`](../lib/content.md)
- [`src/lib/factory_client/`](../lib/factory_client.md)
- [`src/lib/foundation/`](../lib/foundation.md)
- [`src/lib/host_files/`](../lib/host_files.md)
- [`src/lib/host_programs/`](../lib/host_programs.md)
- [`src/lib/machine_sync/`](../lib/machine_sync.md)
- [`src/lib/model_access/`](../lib/model_access.md)
- [`src/lib/previews/`](../lib/previews.md)
- [`src/lib/storage/`](../lib/storage.md)
- [`src/lib/threads/`](../lib/threads.md)

## Imported by

- [`src/backend/`](../backend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UPSTREAM_ERRORS`](routes/upstream.py.md#interface-UPSTREAM_ERRORS) | constant | ×2 | ×2 |  | `src/backend/routes/upstream.py:21-23` |

**`UPSTREAM_ERRORS`** · `src/backend/routes/upstream.py:21-23` · constant · ×2 files · ×2 uses

```python
UPSTREAM_ERRORS
```
