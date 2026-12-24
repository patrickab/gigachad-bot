# `src/lib/plugin_service.py`

Connects each backend worker to the one shared service that runs the project plugins

The backend runs several worker processes, but a plugin must have only one process and its changes must reach pages served by any worker. So a separate plugin service owns the plugins, and this file is the client the routes use to reach it over a local socket.

Consumes:
- The Unix socket named by `GIGACHAD_PLUGINS_SOCKET`, set by `run-backend.sh`, with the service's `/actions`, `/call` and `/live` endpoints

Provides:
- A host object with the same methods and exceptions as the in-process plugin host, so routes do not care which one they use
- `UpstreamUnavailable` when the service does not answer
- Live page events through a WebSocket, with a future that ends once the service is gone

Invariants:
- Status 404 means plugin not found and 422 means the plugin itself failed: the service must answer with the same mapping
- The method set must stay in step with the plugin host in `plugins.py`

State:
- One remote client per worker process, created on first use

Facts:
- Without the environment variable plugins run inside the calling process, which is right only for a backend with a single worker (previews, tests)
- Action calls have no read timeout and no connection limit, since an action may take as long as it needs; only connecting is limited to 10 s
- Closing a worker's client leaves the plugins running in the service

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/plugins.py`](plugins.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/plugin_service.py`](../backend/plugin_service.py.md)
- [`src/backend/routes/plugins.py`](../backend/routes/plugins.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RemotePluginHost`](#interface-RemotePluginHost) | class | ×1 | ×1 | `PluginHost` in the plugin service. Lives on the event loop. | `src/lib/plugin_service.py:37-93` |
| [`SOCKET_VARIABLE`](#interface-SOCKET_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/plugin_service.py:32` |
| [`aclose`](#interface-aclose) | function | ×0 | ×0 | For the end of the worker: close its connections, or its own host with the plugins it runs. | `src/lib/plugin_service.py:112-116` |
| [`host`](#interface-host) | function | ×0 | ×0 | The host this worker's routes use. Call on the event loop. | `src/lib/plugin_service.py:103-109` |

<a id="interface-RemotePluginHost"></a>

**`RemotePluginHost`** · `src/lib/plugin_service.py:37-93` · class · ×1 files · ×1 uses

```python
class RemotePluginHost
```

`PluginHost` in the plugin service. Lives on the event loop.

<a id="interface-SOCKET_VARIABLE"></a>

**`SOCKET_VARIABLE`** · `src/lib/plugin_service.py:32` · constant · ×0 files · ×0 uses

```python
SOCKET_VARIABLE
```

<a id="interface-aclose"></a>

**`aclose`** · `src/lib/plugin_service.py:112-116` · function · ×0 files · ×0 uses

```python
async def aclose() -> None
```

For the end of the worker: close its connections, or its own host with the plugins it runs.

<a id="interface-host"></a>

**`host`** · `src/lib/plugin_service.py:103-109` · function · ×0 files · ×0 uses

```python
def host() -> RemotePluginHost | PluginHost
```

The host this worker's routes use. Call on the event loop.
