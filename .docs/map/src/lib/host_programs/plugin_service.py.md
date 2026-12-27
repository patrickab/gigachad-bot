# `src/lib/host_programs/plugin_service.py`

A backend worker's access to the plugin host all workers share, over the plugin service's Unix socket.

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
