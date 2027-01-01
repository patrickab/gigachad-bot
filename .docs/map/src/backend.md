# `src/backend`

The Python web server behind the app: its web API, access checks, live sync and helper processes.

The frontend reaches stored data, host files, agents and the agent factory through this server. The app has no login of its own: Tailscale, the private network in front of it, names the user in request headers, and areas that run code on the host also need a granted host permission. Guests with a share link need no login and reach one resource; genai-host, the service through which agent threads are started and get their tools, calls with a token of its own.

`server.py` runs in every worker process; at start it updates the database schema and starts the background work, of which a preview or development leaves out some jobs. It refuses requests and WebSockets under a host name it does not know, and HTTP requests that name an untrusted web page as their origin (`websocket_origin.py`). Any other request passes the access checks of its route in `routes/`, if the route has any (dictation, for example, asks for no login); the route leaves most of the work to the backend's libraries. Notebook kernels and plugin servers run in two separate processes (`jupyter_service.py`, `plugin_service.py`), so they survive a backend reload; the workers reach them over local sockets. The backend of a factory preview has neither process: it runs plugin servers itself and offers no notebook kernels. `sync.py` passes database change notifications on to a user's open tabs, and `thread_feed.py` sends them the live events and changes of agent threads. When recording is on, `request_records.py` measures requests, socket messages and event loop lag for the performance reports, and `machine_samples.py` records regularly what the whole machine was doing, in one backend process per machine and not in a preview. `preview_gate.py` is a server of its own on a separate origin: it applies the same host name rule and lets only logins with the host permission, or the local development login, reach the running app copy of a factory task or workspace.

## Boundaries

- The backend listens on the local machine only, behind Tailscale Serve: the identity headers are trustworthy only then, and only under a known host name
- The Jupyter and plugin services check no access themselves: only the workers may call them
- A factory preview runs an agent's code, so it must never share an origin with the real backend or receive identity headers

## Where to change

- Add or change an API address: `src/backend/routes`, `src/backend/server.py`
- Change who counts as a user or may act on the host: `src/backend/identity.py`
- Change which web pages may call the backend, or under which host names it answers: `src/backend/server.py`, `src/backend/websocket_origin.py`
- Change compression, caching or how library errors become HTTP answers: `src/backend/http_plumbing.py`, `src/backend/routes/upstream.py`, `src/backend/server.py`
- Add a periodic background job, or change whether it runs in production, development or a preview: `src/backend/server.py`

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`routes/`](backend/routes.md)                          | The backend's web API: HTTP, live-stream and WebSocket addresses the app calls, one file per topic. |
| [`__init__.py`](backend/__init__.py.md)                 | Empty file that makes the backend folder an importable Python package. |
| [`http_plumbing.py`](backend/http_plumbing.py.md)       | Shared HTTP helpers of the backend: error mapping, event streams, image decoding, content policy, caching, compression. |
| [`identity.py`](backend/identity.py.md)                 | Works out who sends a request and whether they may act on the host machine. |
| [`install_deps.py`](backend/install_deps.py.md)         | Installs Node.js and the locked frontend packages, and repairs outdated lock files in development. |
| [`jupyter_service.py`](backend/jupyter_service.py.md)   | Separate process that runs the Jupyter Server and its notebook kernels for all backend workers. |
| [`machine_samples.py`](backend/machine_samples.py.md)   | Samples what the whole machine is doing every few seconds, so that slow moments can be explained. |
| [`plugin_service.py`](backend/plugin_service.py.md)     | Separate process that runs the servers of project plugins for all backend workers. |
| [`preview_gate.py`](backend/preview_gate.py.md)         | Access gate in front of factory previews: lets only logins with host access reach a preview's running app. |
| [`preview_picker.js`](backend/preview_picker.js.md)     | Lets the user point at an element of a framed preview: the gate adds this script to the pages it serves into the app's… |
| [`request_records.py`](backend/request_records.py.md)   | Records how the backend performs and runs the hourly jobs that compact and export the stored records. |
| [`reverse_proxy.py`](backend/reverse_proxy.py.md)       | Shared helpers for passing HTTP answers and WebSockets from another local server on to the browser. |
| [`server.py`](backend/server.py.md)                     | The backend application: puts together all routes, browser access rules, background services and the built web app. |
| [`sync.py`](backend/sync.py.md)                         | Passes database change notifications on to each user's open browser tabs, so devices stay in sync. |
| [`thread_feed.py`](backend/thread_feed.py.md)           | Serves the page's agent-thread socket: live events of subscribed threads and notices that something changed. |
| [`ui.py`](backend/ui.py.md)                             | Serves the built web app's static files from the backend's own address and sets how long browsers keep them. |
| [`websocket_origin.py`](backend/websocket_origin.py.md) | Decides under which host names the backend answers and which web pages may reach it, to stop hostile sites. |

## Entry points

- [`src/backend/install_deps.py`](backend/install_deps.py.md) — Command `python src/backend/install_deps.py`
- [`src/backend/jupyter_service.py`](backend/jupyter_service.py.md) — Jupyter service, started by `run-backend.sh` before the workers
- [`src/backend/plugin_service.py`](backend/plugin_service.py.md) — Plugin service, started by `run-backend.sh` before the workers
- [`src/backend/preview_gate.py`](backend/preview_gate.py.md) — Preview gate, run with uvicorn on port 30185
- [`src/backend/server.py`](backend/server.py.md) — Backend app

## Imports from

- [`src/`](../src.md)
- [`src/lib/assistant/`](lib/assistant.md)
- [`src/lib/content/`](lib/content.md)
- [`src/lib/factory_client/`](lib/factory_client.md)
- [`src/lib/foundation/`](lib/foundation.md)
- [`src/lib/host_files/`](lib/host_files.md)
- [`src/lib/host_programs/`](lib/host_programs.md)
- [`src/lib/machine_sync/`](lib/machine_sync.md)
- [`src/lib/model_access/`](lib/model_access.md)
- [`src/lib/previews/`](lib/previews.md)
- [`src/lib/storage/`](lib/storage.md)
- [`src/lib/threads/`](lib/threads.md)

## Imported by

- [`perf/bench/`](../perf/bench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`METHODS`](backend/reverse_proxy.py.md#interface-METHODS) | constant | ×1 | ×1 |  | `src/backend/reverse_proxy.py:18` |
| [`UiFiles`](backend/ui.py.md#interface-UiFiles) | class | ×1 | ×1 | The current build. Pages still open on a former build get its files while that build is kept. | `src/backend/ui.py:24-78` |
| [`relay_websocket`](backend/reverse_proxy.py.md#interface-relay_websocket) | function | ×1 | ×1 | Accept *websocket* and relay both ways until either side closes, then close both. | `src/backend/reverse_proxy.py:54-65` |
| [`streaming_response`](backend/reverse_proxy.py.md#interface-streaming_response) | function | ×1 | ×1 | Relay the open *upstream* answer unbuffered, without the headers whose lowercase name *drop* refuses. | `src/backend/reverse_proxy.py:68-77` |

**`METHODS`** · `src/backend/reverse_proxy.py:18` · constant · ×1 files · ×1 uses

```python
METHODS
```

**`UiFiles`** · `src/backend/ui.py:24-78` · class · ×1 files · ×1 uses

```python
class UiFiles(StaticFiles)
```

The current build. Pages still open on a former build get its files while that build is kept.

**`relay_websocket`** · `src/backend/reverse_proxy.py:54-65` · function · ×1 files · ×1 uses

```python
async def relay_websocket(websocket: WebSocket, upstream: ClientConnection) -> None
```

Accept *websocket* and relay both ways until either side closes, then close both.

**`streaming_response`** · `src/backend/reverse_proxy.py:68-77` · function · ×1 files · ×1 uses

```python
def streaming_response(upstream: httpx.Response, drop: Callable[[str], bool] | None = None) -> StreamingResponse
```

Relay the open *upstream* answer unbuffered, without the headers whose lowercase name *drop* refuses.
