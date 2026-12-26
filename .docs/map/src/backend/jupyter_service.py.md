# `src/backend/jupyter_service.py`

Separate process that runs the Jupyter Server and its notebook kernels for all backend workers.
Entry: Jupyter service, started by `run-backend.sh` before the workers

Production runs the backend as several workers, development reloads it on a code change. One separate process keeps a single server and one map from notebook to kernel, so running kernels survive a reload or a worker's restart, but not a restart of `run-backend.sh`, which starts and stops both.

Consumes:
- The Jupyter host library, whose operations the routes mirror
- Requests from backend workers over the Unix socket `GIGACHAD_JUPYTER_SOCKET`

Provides:
- Starting, moving and stopping kernels, and a filtered HTTP and WebSocket proxy to the Jupyter Server

Invariants:
- It does no access checks of its own: workers check the browser, and the socket's folder must be open to the host user only
- Exactly one process may run it, else notebooks would have several kernel maps
- Only allowed paths and methods are proxied: the HTTP proxy route answers 404 to the rest, and a WebSocket on another path is closed before it is accepted

State:
- The running Jupyter Server, its token and the notebook-to-kernel map, in memory

Facts:
- Kernels end when this process ends
- An unreachable server closes a WebSocket with code 1013 (try again later)

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/backend/reverse_proxy.py`](reverse_proxy.py.md)
- [`src/backend/routes/upstream.py`](routes/upstream.py.md)
- [`src/lib/foundation/process_owner.py`](../lib/foundation/process_owner.py.md)
- [`src/lib/foundation/upstream.py`](../lib/foundation/upstream.py.md)
- [`src/lib/host_programs/jupyter.py`](../lib/host_programs/jupyter.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KernelsUnder`](#interface-KernelsUnder) | class | ×0 | ×0 |  | `src/backend/jupyter_service.py:48-49` |
| [`MoveKernel`](#interface-MoveKernel) | class | ×0 | ×0 |  | `src/backend/jupyter_service.py:43-45` |
| [`StartKernel`](#interface-StartKernel) | class | ×0 | ×0 |  | `src/backend/jupyter_service.py:37-40` |
| [`app`](#interface-app) | constant | ×0 | ×0 |  | `src/backend/jupyter_service.py:60` |
| [`check_session`](#interface-check_session) | function | ×0 | ×0 |  | `src/backend/jupyter_service.py:97-99` |
| [`health`](#interface-health) | function | ×0 | ×0 |  | `src/backend/jupyter_service.py:64-65` |
| [`kernelspecs`](#interface-kernelspecs) | function | ×0 | ×0 |  | `src/backend/jupyter_service.py:69-70` |
| [`lifespan`](#interface-lifespan) | function | ×0 | ×0 |  | `src/backend/jupyter_service.py:53-57` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/jupyter_service.py:34` |
| [`move_kernel`](#interface-move_kernel) | function | ×0 | ×0 |  | `src/backend/jupyter_service.py:85-87` |
| [`proxy_http`](#interface-proxy_http) | function | ×0 | ×0 |  | `src/backend/jupyter_service.py:103-108` |
| [`proxy_websocket`](#interface-proxy_websocket) | function | ×0 | ×0 |  | `src/backend/jupyter_service.py:112-124` |
| [`shutdown_kernel`](#interface-shutdown_kernel) | function | ×0 | ×0 |  | `src/backend/jupyter_service.py:79-81` |
| [`shutdown_kernels_under`](#interface-shutdown_kernels_under) | function | ×0 | ×0 |  | `src/backend/jupyter_service.py:91-93` |
| [`start_kernel`](#interface-start_kernel) | function | ×0 | ×0 |  | `src/backend/jupyter_service.py:74-75` |

<a id="interface-KernelsUnder"></a>

**`KernelsUnder`** · `src/backend/jupyter_service.py:48-49` · class · ×0 files · ×0 uses

```python
class KernelsUnder(BaseModel)
```

<a id="interface-MoveKernel"></a>

**`MoveKernel`** · `src/backend/jupyter_service.py:43-45` · class · ×0 files · ×0 uses

```python
class MoveKernel(BaseModel)
```

<a id="interface-StartKernel"></a>

**`StartKernel`** · `src/backend/jupyter_service.py:37-40` · class · ×0 files · ×0 uses

```python
class StartKernel(BaseModel)
```

<a id="interface-app"></a>

**`app`** · `src/backend/jupyter_service.py:60` · constant · ×0 files · ×0 uses

```python
app
```

<a id="interface-check_session"></a>

**`check_session`** · `src/backend/jupyter_service.py:97-99` · function · ×0 files · ×0 uses

```python
async def check_session(request: Request, method: str = Query(...)) -> Response
```

<a id="interface-health"></a>

**`health`** · `src/backend/jupyter_service.py:64-65` · function · ×0 files · ×0 uses

```python
async def health() -> dict[str, str]
```

<a id="interface-kernelspecs"></a>

**`kernelspecs`** · `src/backend/jupyter_service.py:69-70` · function · ×0 files · ×0 uses

```python
async def kernelspecs(path: str = Query(...)) -> KernelSpecList
```

<a id="interface-lifespan"></a>

**`lifespan`** · `src/backend/jupyter_service.py:53-57` · function · ×0 files · ×0 uses

```python
async def lifespan(_app: FastAPI) -> AsyncIterator[None]
```

<a id="interface-log"></a>

**`log`** · `src/backend/jupyter_service.py:34` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_kernel"></a>

**`move_kernel`** · `src/backend/jupyter_service.py:85-87` · function · ×0 files · ×0 uses

```python
async def move_kernel(request: MoveKernel) -> Response
```

<a id="interface-proxy_http"></a>

**`proxy_http`** · `src/backend/jupyter_service.py:103-108` · function · ×0 files · ×0 uses

```python
async def proxy_http(path: str, request: Request) -> Response
```

<a id="interface-proxy_websocket"></a>

**`proxy_websocket`** · `src/backend/jupyter_service.py:112-124` · function · ×0 files · ×0 uses

```python
async def proxy_websocket(websocket: WebSocket, path: str) -> None
```

<a id="interface-shutdown_kernel"></a>

**`shutdown_kernel`** · `src/backend/jupyter_service.py:79-81` · function · ×0 files · ×0 uses

```python
async def shutdown_kernel(path: str = Query(...)) -> Response
```

<a id="interface-shutdown_kernels_under"></a>

**`shutdown_kernels_under`** · `src/backend/jupyter_service.py:91-93` · function · ×0 files · ×0 uses

```python
async def shutdown_kernels_under(request: KernelsUnder) -> Response
```

<a id="interface-start_kernel"></a>

**`start_kernel`** · `src/backend/jupyter_service.py:74-75` · function · ×0 files · ×0 uses

```python
async def start_kernel(request: StartKernel) -> KernelRef
```
