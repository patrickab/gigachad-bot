# `src/lib/host_programs/jupyter_service.py`

Lets every backend worker use the one Jupyter service over its Unix socket.

Consumes:
- The Jupyter service at `GIGACHAD_JUPYTER_SOCKET`

Provides:
- The host methods the routes call, with the same upstream errors

Facts:
- A service that does not answer counts as having no kernels

## Directory

- [`src/lib/host_programs/`](../host_programs.md)

## Imports

- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/host_programs/jupyter.py`](jupyter.py.md)

## Imported by

- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/jupyter.py`](../../backend/routes/jupyter.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RemoteJupyterHost`](#interface-RemoteJupyterHost) | class | ×1 | ×6 | `JupyterHost` in the Jupyter service, safe to call from any thread. | `src/lib/host_programs/jupyter_service.py:63-162` |
| [`SOCKET_VARIABLE`](#interface-SOCKET_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/host_programs/jupyter_service.py:39` |
| [`aclose`](#interface-aclose) | function | ×0 | ×0 | Close the worker's clients to the service. | `src/lib/host_programs/jupyter_service.py:183-188` |
| [`host`](#interface-host) | function | ×0 | ×0 | The worker's way to the Jupyter service (tests put an in-process `JupyterHost` in its place). | `src/lib/host_programs/jupyter_service.py:174-180` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_programs/jupyter_service.py:37` |

<a id="interface-RemoteJupyterHost"></a>

**`RemoteJupyterHost`** · `src/lib/host_programs/jupyter_service.py:63-162` · class · ×1 files · ×6 uses

```python
class RemoteJupyterHost
```

`JupyterHost` in the Jupyter service, safe to call from any thread.

<a id="interface-SOCKET_VARIABLE"></a>

**`SOCKET_VARIABLE`** · `src/lib/host_programs/jupyter_service.py:39` · constant · ×0 files · ×0 uses

```python
SOCKET_VARIABLE
```

<a id="interface-aclose"></a>

**`aclose`** · `src/lib/host_programs/jupyter_service.py:183-188` · function · ×0 files · ×0 uses

```python
async def aclose() -> None
```

Close the worker's clients to the service.

<a id="interface-host"></a>

**`host`** · `src/lib/host_programs/jupyter_service.py:174-180` · function · ×0 files · ×0 uses

```python
def host() -> RemoteJupyterHost | JupyterHost
```

The worker's way to the Jupyter service (tests put an in-process `JupyterHost` in its place).

<a id="interface-log"></a>

**`log`** · `src/lib/host_programs/jupyter_service.py:37` · constant · ×0 files · ×0 uses

```python
log
```
