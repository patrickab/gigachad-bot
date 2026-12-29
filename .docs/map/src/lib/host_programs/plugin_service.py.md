# `src/lib/host_programs/plugin_service.py`

Gives each backend worker access to the plugin host all workers share, over the plugin service's Unix socket.

Plugin processes should exist once, not once per backend worker. This picks the shared service when one is configured and otherwise uses a plugin host inside the process.

Consumes:
- The plugin service's `/actions`, `/call` and `/live` endpoints on the socket named by `GIGACHAD_PLUGINS_SOCKET`
- The in-process plugin host and its error types

Provides:
- Listing and calling a plugin's actions and following its live page events, with the same not-found and plugin-failed errors as the local host
- `UpstreamUnavailable` when the service does not answer
- One shutdown call that only disconnects from the service, or closes the in-process host with its plugins

Facts:
- Without the socket variable each process runs its own host, which is only right for a single worker
- Action calls have no time limit and no connection limit; only connecting times out
- The live page context yields a future that finishes once the service connection is gone

## Directory

- [`src/lib/host_programs/`](../host_programs.md)

## Imports

- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/host_programs/plugins.py`](plugins.py.md)

## Imported by

- [`src/backend/plugin_service.py`](../../backend/plugin_service.py.md)
- [`src/backend/routes/plugins.py`](../../backend/routes/plugins.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RemotePluginHost`](#interface-RemotePluginHost) | class | ×1 | ×1 | `PluginHost` in the plugin service; `UpstreamUnavailable` when it does not answer. Lives on the event loop. | `src/lib/host_programs/plugin_service.py:29-85` |
| [`SOCKET_VARIABLE`](#interface-SOCKET_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugin_service.py:24` |
| [`aclose`](#interface-aclose) | function | ×0 | ×0 | Close the connections to the service, or this process's own host with its plugins. | `src/lib/host_programs/plugin_service.py:105-109` |
| [`host`](#interface-host) | function | ×0 | ×0 | The plugin service's host, or this process's own without `GIGACHAD_PLUGINS_SOCKET`. Call on the event loop. | `src/lib/host_programs/plugin_service.py:95-102` |

<a id="interface-RemotePluginHost"></a>

**`RemotePluginHost`** · `src/lib/host_programs/plugin_service.py:29-85` · class · ×1 files · ×1 uses

```python
class RemotePluginHost
```

`PluginHost` in the plugin service; `UpstreamUnavailable` when it does not answer. Lives on the event loop.

<a id="interface-SOCKET_VARIABLE"></a>

**`SOCKET_VARIABLE`** · `src/lib/host_programs/plugin_service.py:24` · constant · ×0 files · ×0 uses

```python
SOCKET_VARIABLE
```

<a id="interface-aclose"></a>

**`aclose`** · `src/lib/host_programs/plugin_service.py:105-109` · function · ×0 files · ×0 uses

```python
async def aclose() -> None
```

Close the connections to the service, or this process's own host with its plugins.

<a id="interface-host"></a>

**`host`** · `src/lib/host_programs/plugin_service.py:95-102` · function · ×0 files · ×0 uses

```python
def host() -> RemotePluginHost | PluginHost
```

The plugin service's host, or this process's own without `GIGACHAD_PLUGINS_SOCKET`. Call on the event loop.
