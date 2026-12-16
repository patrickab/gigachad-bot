# `src/lib/jupyter_service.py`

The backend workers' side of the Jupyter service (`backend.jupyter_service`), over its Unix socket…

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/jupyter.py`](jupyter.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/jupyter.py`](../backend/routes/jupyter.py.md)
- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RemoteJupyterHost`](#interface-RemoteJupyterHost) | class | ×1 | ×6 | `JupyterHost` in the Jupyter service, safe to call from any thread. | `src/lib/jupyter_service.py:62-161` |
| [`SOCKET_VARIABLE`](#interface-SOCKET_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/jupyter_service.py:38` |
| [`aclose`](#interface-aclose) | function | ×0 | ×0 | Close the worker's clients to the service. | `src/lib/jupyter_service.py:182-187` |
| [`host`](#interface-host) | function | ×0 | ×0 | The worker's way to the Jupyter service (tests put an in-process `JupyterHost` in its place). | `src/lib/jupyter_service.py:173-179` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/jupyter_service.py:36` |

<a id="interface-RemoteJupyterHost"></a>

**`RemoteJupyterHost`** · `src/lib/jupyter_service.py:62-161` · class · ×1 files · ×6 uses

```python
class RemoteJupyterHost
```

`JupyterHost` in the Jupyter service, safe to call from any thread.

<a id="interface-SOCKET_VARIABLE"></a>

**`SOCKET_VARIABLE`** · `src/lib/jupyter_service.py:38` · constant · ×0 files · ×0 uses

```python
SOCKET_VARIABLE
```

<a id="interface-aclose"></a>

**`aclose`** · `src/lib/jupyter_service.py:182-187` · function · ×0 files · ×0 uses

```python
async def aclose() -> None
```

Close the worker's clients to the service.

<a id="interface-host"></a>

**`host`** · `src/lib/jupyter_service.py:173-179` · function · ×0 files · ×0 uses

```python
def host() -> RemoteJupyterHost | JupyterHost
```

The worker's way to the Jupyter service (tests put an in-process `JupyterHost` in its place).

<a id="interface-log"></a>

**`log`** · `src/lib/jupyter_service.py:36` · constant · ×0 files · ×0 uses

```python
log
```
