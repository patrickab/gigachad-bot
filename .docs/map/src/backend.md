# `src/backend`

The FastAPI backend: app assembly, identity and access gates, background services and one router file per route family.

`server.py` runs in every uvicorn worker (one in development, two by default in production) and starts the per-process background tasks. The factory preview gate (`preview_gate.py`) is a separate small app started by `run-preview-gate.sh`.

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`routes/`](backend/routes.md)                          | FastAPI routers of the backend: one file per route family, mounted by server.py under /api. |
| [`__init__.py`](backend/__init__.py.md)                 | Empty file that makes the backend folder an importable Python package. |
| [`http_plumbing.py`](backend/http_plumbing.py.md)       | Shared HTTP helpers of the backend: error mapping, event streams, image decoding, caching and compression. |
| [`identity.py`](backend/identity.py.md)                 | Works out who sends a request and whether they may act on the host machine. |
| [`install_deps.py`](backend/install_deps.py.md)         | Installs Node.js and the locked frontend packages, and repairs outdated lock files in development. |
| [`jupyter_service.py`](backend/jupyter_service.py.md)   | Separate process that runs the Jupyter Server and its notebook kernels for all backend workers. |
| [`plugin_service.py`](backend/plugin_service.py.md)     | Separate process that runs the servers of project plugins for all backend workers. |
| [`preview_gate.py`](backend/preview_gate.py.md)         | Access gate in front of factory previews: lets only the owner's browser reach a task's running app. |
| [`reverse_proxy.py`](backend/reverse_proxy.py.md)       | Shared helpers for passing HTTP answers and WebSockets from another local server on to the browser. |
| [`server.py`](backend/server.py.md)                     | The backend application: puts together all routes, browser access rules and background services. |
| [`sync.py`](backend/sync.py.md)                         | Passes database change notifications on to each user's open browser tabs, so devices stay in sync. |
| [`websocket_origin.py`](backend/websocket_origin.py.md) | Decides which web pages may open sockets or send changes to the backend, to stop hostile sites. |

## Entry points

- [`src/backend/install_deps.py`](backend/install_deps.py.md) — Command `python src/backend/install_deps.py`
- [`src/backend/jupyter_service.py`](backend/jupyter_service.py.md) — Jupyter service, started by `run-backend.sh` before the workers
- [`src/backend/plugin_service.py`](backend/plugin_service.py.md) — Plugin service, started by `run-backend.sh` before the workers
- [`src/backend/preview_gate.py`](backend/preview_gate.py.md) — Preview gate, run with uvicorn on port 30185
- [`src/backend/server.py`](backend/server.py.md) — Backend app

## Imports from

- [`src/`](../src.md)
- [`src/lib/`](lib.md)
- [`src/lib/prompts/`](lib/prompts.md)
- [`src/lib/workbench/`](lib/workbench.md)
