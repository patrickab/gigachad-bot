# `src/backend`

The FastAPI backend: app assembly, identity and access gates, background services and one router file per route family.

`server.py` runs in every uvicorn worker (one in development, two by default in production) and starts the per-process background tasks. The factory preview gate (`preview_gate.py`) is a separate small app started by `run-preview-gate.sh`.

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`routes/`](backend/routes.md)                            | FastAPI routers of the backend: one file per route family, mounted by server.py under /api. |
| [`__init__.py`](backend/__init__.py.md)                   | ? |
| [`http_plumbing.py`](backend/http_plumbing.py.md)         | HTTP plumbing shared by the routes: exception-to-status mapping, SSE responses, inline image decoding and response… |
| [`identity.py`](backend/identity.py.md)                   | Trusted Tailnet identity and browser-device registration. |
| [`install_deps.py`](backend/install_deps.py.md)           | Dev-time installer of the locked Python and npm dependencies, repairing a stale lock outside production. |
| [`jupyter_service.py`](backend/jupyter_service.py.md)     | The Jupyter service: the one process that runs the Jupyter Server, its kernels and the map from notebook to kernel. |
| [`learnharness_gate.py`](backend/learnharness_gate.py.md) | Tailnet identity gate in front of LearnHarness, for browsers on other devices. |
| [`preview_gate.py`](backend/preview_gate.py.md)           | Identity gate proxying every factory preview through one loopback port, admitting only host-capable logins. |
| [`reverse_proxy.py`](backend/reverse_proxy.py.md)         | Reverse-proxy plumbing shared by the Tailnet gates (LearnHarness, factory previews) and the Jupyter proxy route. |
| [`server.py`](backend/server.py.md)                       | Assembles the FastAPI backend: middleware, routers and the lifespan that starts its background tasks. |
| [`sync.py`](backend/sync.py.md)                           | Fan PostgreSQL change notifications out to per-user subscribers. |
| [`websocket_origin.py`](backend/websocket_origin.py.md)   | Which browser origins may reach the host (terminals, file watching, Jupyter kernels): WebSocket upgrades and changing… |

## Imports from

- [`src/`](../src.md)
- [`src/lib/`](lib.md)
- [`src/lib/prompts/`](lib/prompts.md)
- [`src/lib/workbench/`](lib/workbench.md)
