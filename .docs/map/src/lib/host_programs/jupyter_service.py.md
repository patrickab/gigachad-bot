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
| [`RemoteJupyterHost`](#interface-RemoteJupyterHost) | class | ×1 | ×1 | `JupyterHost` in the Jupyter service, safe to call from any thread. | `src/lib/host_programs/jupyter_service.py:56-157` |
| [`SOCKET_VARIABLE`](#interface-SOCKET_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/host_programs/jupyter_service.py:32` |
| [`aclose`](#interface-aclose) | function | ×0 | ×0 |  | `src/lib/host_programs/jupyter_service.py:177-181` |
| [`host`](#interface-host) | function | ×0 | ×0 |  | `src/lib/host_programs/jupyter_service.py:169-174` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_programs/jupyter_service.py:30` |

<a id="interface-RemoteJupyterHost"></a>

**`RemoteJupyterHost`** · `src/lib/host_programs/jupyter_service.py:56-157` · class · ×1 files · ×1 uses

```python
class RemoteJupyterHost
```

`JupyterHost` in the Jupyter service, safe to call from any thread.

`move_kernel` and `shutdown_kernels_under` only log a warning when the service does not answer.

<a id="interface-SOCKET_VARIABLE"></a>

**`SOCKET_VARIABLE`** · `src/lib/host_programs/jupyter_service.py:32` · constant · ×0 files · ×0 uses

```python
SOCKET_VARIABLE
```

<a id="interface-aclose"></a>

**`aclose`** · `src/lib/host_programs/jupyter_service.py:177-181` · function · ×0 files · ×0 uses

```python
async def aclose() -> None
```

<a id="interface-host"></a>

**`host`** · `src/lib/host_programs/jupyter_service.py:169-174` · function · ×0 files · ×0 uses

```python
def host() -> RemoteJupyterHost | JupyterHost
```

<a id="interface-log"></a>

**`log`** · `src/lib/host_programs/jupyter_service.py:30` · constant · ×0 files · ×0 uses

```python
log
```
