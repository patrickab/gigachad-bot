# `src/lib/jupyter_service.py`

The web backend's client for the separate Jupyter service that runs notebook kernels.

The backend can have several worker processes, but notebooks need one shared Jupyter server and one map of kernels. Workers therefore call a single service over a Unix socket. The client offers the same methods as the in-process host, so routes do not notice the difference.

Consumes:
- The Jupyter service's HTTP and WebSocket routes on the socket named by `GIGACHAD_JUPYTER_SOCKET`

Provides:
- Kernel listing, start, move and shutdown, plus the streaming proxy for browser traffic
- The same failure types the in-process host raises, restored from the service's status codes; a refusal with status 502, such as a failed `ipykernel` install, comes back as `UpstreamContractError`

Invariants:
- Its methods must stay in step with the in-process host and with the service's routes

State:
- One lazily created client per process, holding a sync and an async HTTP client

Facts:
- Moving a kernel or ending those below a path is only logged when the service is down, since its kernels end with it
- Ending a single notebook's kernel does raise when the service is down
- The kernel start timeout of 240 seconds is meant to cover the server start plus the `ipykernel` install, whose own limits add up to 260 seconds (two waits of 40 and one of 180)
- A proxied answer of 502 or 503 is raised as a service failure instead of being passed through
- Tests put an in-process host in place of the client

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
