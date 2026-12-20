# `src/backend`

?

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`routes/`](backend/routes.md)                            | FastAPI routers of the backend: one file per route family, mounted by server.py under /api. |
| [`__init__.py`](backend/__init__.py.md)                   | ? |
| [`http_plumbing.py`](backend/http_plumbing.py.md)         | HTTP plumbing shared by the routes: exception-to-status mapping, SSE responses, inline image decoding and response… |
| [`identity.py`](backend/identity.py.md)                   | Trusted Tailnet identity and browser-device registration. |
| [`install_deps.py`](backend/install_deps.py.md)           | ? |
| [`jupyter_service.py`](backend/jupyter_service.py.md)     | The Jupyter service: the one process that runs the Jupyter Server, its kernels and the map from notebook to kernel. |
| [`learnharness_gate.py`](backend/learnharness_gate.py.md) | Tailnet identity gate in front of LearnHarness, for browsers on other devices. |
| [`preview_gate.py`](backend/preview_gate.py.md)           | Identity gate in front of every factory preview: one port for all of them, picked by the URL path. |
| [`reverse_proxy.py`](backend/reverse_proxy.py.md)         | Reverse-proxy plumbing shared by the Tailnet gates (LearnHarness, factory previews) and the Jupyter proxy route. |
| [`server.py`](backend/server.py.md)                       | FastAPI app assembly: middleware, routers and lifespan of the backend. Works with config and backend.websocket_origin.… |
| [`sync.py`](backend/sync.py.md)                           | Fan PostgreSQL change notifications out to per-user subscribers. |
| [`websocket_origin.py`](backend/websocket_origin.py.md)   | Which browser origins may reach the host (terminals, file watching, Jupyter kernels): WebSocket upgrades and changing… |

## Imports from

- [`src/`](../src.md)
- [`src/lib/`](lib.md)
- [`src/lib/prompts/`](lib/prompts.md)
- [`src/lib/workbench/`](lib/workbench.md)
