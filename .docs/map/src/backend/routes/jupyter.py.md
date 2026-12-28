# `src/backend/routes/jupyter.py`

Lets the browser run notebooks: starts and stops a notebook's kernel and relays traffic to the Jupyter server.

Kernels run as the host user, so this file is the security boundary: it checks the login, the page the request came from and the notebook's path. The Jupyter service, one process shared by all backend workers, does the actual work.

Consumes:
- The Jupyter service: kernels, specs and the upstream connection.
- File roots: which notebooks may be reached.

Provides:
- One kernel per notebook, started in the mounted root or worktree holding it so that repo-relative paths resolve, else in the notebook's own folder.
- A restricted relay, HTTP and WebSocket, to the Jupyter Server API.

Invariants:
- Every route needs host access. Changes and WebSockets also need a trusted origin; a read without an origin is refused only when the browser marks it as coming from another site.
- New kernels start only through the kernel route; the only changes the relay allows are a kernel's restart, interrupt and end, plus sessions of kernels started that way.
- The browser's credentials are replaced by the server's token before a request goes upstream.
- File roots are asked in a worker thread, as they can run git per mounted clone.

Facts:
- Session requests are read whole, at most 64 KB, because their body is checked before it is forwarded.
- The relay stays out of the OpenAPI schema, so the frontend has no generated types for it.
- Relay paths that are not allowed answer 404, disallowed methods 405.
- Tests replace the service with an in-process host through the dependency.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/reverse_proxy.py`](../reverse_proxy.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/foundation/upstream.py`](../../lib/foundation/upstream.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_programs/jupyter.py`](../../lib/host_programs/jupyter.py.md)
- [`src/lib/host_programs/jupyter_service.py`](../../lib/host_programs/jupyter_service.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnyJupyterHost`](#interface-AnyJupyterHost) | constant | ×0 | ×0 |  | `src/backend/routes/jupyter.py:38` |
| [`StartKernelRequest`](#interface-StartKernelRequest) | class | ×0 | ×0 |  | `src/backend/routes/jupyter.py:41-43` |
| [`get_jupyter_host`](#interface-get_jupyter_host) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:46-47` |
| [`list_kernelspecs`](#interface-list_kernelspecs) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:59-63` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/jupyter.py:30` |
| [`proxy_http`](#interface-proxy_http) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:106-118` |
| [`proxy_websocket`](#interface-proxy_websocket) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:122-141` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/jupyter.py:32` |
| [`shutdown_kernel`](#interface-shutdown_kernel) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:76-81` |
| [`start_kernel`](#interface-start_kernel) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:67-72` |

<a id="interface-AnyJupyterHost"></a>

**`AnyJupyterHost`** · `src/backend/routes/jupyter.py:38` · constant · ×0 files · ×0 uses

```python
AnyJupyterHost
```

<a id="interface-StartKernelRequest"></a>

**`StartKernelRequest`** · `src/backend/routes/jupyter.py:41-43` · class · ×0 files · ×0 uses

```python
class StartKernelRequest(BaseModel)
```

<a id="interface-get_jupyter_host"></a>

**`get_jupyter_host`** · `src/backend/routes/jupyter.py:46-47` · function · ×0 files · ×0 uses

```python
def get_jupyter_host() -> AnyJupyterHost
```

<a id="interface-list_kernelspecs"></a>

**`list_kernelspecs`** · `src/backend/routes/jupyter.py:59-63` · function · ×0 files · ×0 uses

```python
async def list_kernelspecs(
    path: str = Query(...), host: AnyJupyterHost = Depends(get_jupyter_host), roots: FileRoots = Depends(get_file_roots)
) -> KernelSpecList
```

<a id="interface-log"></a>

**`log`** · `src/backend/routes/jupyter.py:30` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-proxy_http"></a>

**`proxy_http`** · `src/backend/routes/jupyter.py:106-118` · function · ×0 files · ×0 uses

```python
async def proxy_http(path: str, request: Request, host: AnyJupyterHost = Depends(get_jupyter_host)) -> Response
```

<a id="interface-proxy_websocket"></a>

**`proxy_websocket`** · `src/backend/routes/jupyter.py:122-141` · function · ×0 files · ×0 uses

```python
async def proxy_websocket(
    websocket: WebSocket,
    path: str,
    identity: RequestIdentity = Depends(get_request_identity),
    host: AnyJupyterHost = Depends(get_jupyter_host),
) -> None
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/jupyter.py:32` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-shutdown_kernel"></a>

**`shutdown_kernel`** · `src/backend/routes/jupyter.py:76-81` · function · ×0 files · ×0 uses

```python
async def shutdown_kernel(
    path: str = Query(...), host: AnyJupyterHost = Depends(get_jupyter_host), roots: FileRoots = Depends(get_file_roots)
) -> Response
```

<a id="interface-start_kernel"></a>

**`start_kernel`** · `src/backend/routes/jupyter.py:67-72` · function · ×0 files · ×0 uses

```python
async def start_kernel(
    req: StartKernelRequest, host: AnyJupyterHost = Depends(get_jupyter_host), roots: FileRoots = Depends(get_file_roots)
) -> KernelRef
```
