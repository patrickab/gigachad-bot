# `src/lib/host_programs/plugin_service.py`

The backend workers' way to the one `lib.host_programs.plugins.PluginHost`, which `backend.plugin_service` runs.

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
| [`RemotePluginHost`](#interface-RemotePluginHost) | class | ×1 | ×1 | `PluginHost` in the plugin service. Lives on the event loop. | `src/lib/host_programs/plugin_service.py:37-93` |
| [`SOCKET_VARIABLE`](#interface-SOCKET_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugin_service.py:32` |
| [`aclose`](#interface-aclose) | function | ×0 | ×0 | For the end of the worker: close its connections, or its own host with the plugins it runs. | `src/lib/host_programs/plugin_service.py:112-116` |
| [`host`](#interface-host) | function | ×0 | ×0 | The host this worker's routes use. Call on the event loop. | `src/lib/host_programs/plugin_service.py:103-109` |

<a id="interface-RemotePluginHost"></a>

**`RemotePluginHost`** · `src/lib/host_programs/plugin_service.py:37-93` · class · ×1 files · ×1 uses

```python
class RemotePluginHost
```

`PluginHost` in the plugin service. Lives on the event loop.

<a id="interface-SOCKET_VARIABLE"></a>

**`SOCKET_VARIABLE`** · `src/lib/host_programs/plugin_service.py:32` · constant · ×0 files · ×0 uses

```python
SOCKET_VARIABLE
```

<a id="interface-aclose"></a>

**`aclose`** · `src/lib/host_programs/plugin_service.py:112-116` · function · ×0 files · ×0 uses

```python
async def aclose() -> None
```

For the end of the worker: close its connections, or its own host with the plugins it runs.

<a id="interface-host"></a>

**`host`** · `src/lib/host_programs/plugin_service.py:103-109` · function · ×0 files · ×0 uses

```python
def host() -> RemotePluginHost | PluginHost
```

The host this worker's routes use. Call on the event loop.
