# `src/backend/routes/jupyter.py`

Jupyter notebooks for logins with host access (`backend.identity.HOST_CAPABILITY`), kernels run as the host user.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/reverse_proxy.py`](../reverse_proxy.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/file_roots.py`](../../lib/file_roots.py.md)
- [`src/lib/jupyter.py`](../../lib/jupyter.py.md)
- [`src/lib/jupyter_service.py`](../../lib/jupyter_service.py.md)
- [`src/lib/upstream.py`](../../lib/upstream.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StartKernelRequest`](#interface-StartKernelRequest) | class | ×0 | ×0 |  | `src/backend/routes/jupyter.py:51-53` |
| [`get_jupyter_host`](#interface-get_jupyter_host) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:56-57` |
| [`list_kernelspecs`](#interface-list_kernelspecs) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:76-79` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/jupyter.py:42` |
| [`proxy_http`](#interface-proxy_http) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:118-130` |
| [`proxy_websocket`](#interface-proxy_websocket) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:134-153` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/jupyter.py:44` |
| [`shutdown_kernel`](#interface-shutdown_kernel) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:91-95` |
| [`start_kernel`](#interface-start_kernel) | function | ×0 | ×0 |  | `src/backend/routes/jupyter.py:83-87` |

<a id="interface-StartKernelRequest"></a>

**`StartKernelRequest`** · `src/backend/routes/jupyter.py:51-53` · class · ×0 files · ×0 uses

```python
class StartKernelRequest(BaseModel)
```

<a id="interface-get_jupyter_host"></a>

**`get_jupyter_host`** · `src/backend/routes/jupyter.py:56-57` · function · ×0 files · ×0 uses

```python
def get_jupyter_host() -> RemoteJupyterHost
```

<a id="interface-list_kernelspecs"></a>

**`list_kernelspecs`** · `src/backend/routes/jupyter.py:76-79` · function · ×0 files · ×0 uses

```python
async def list_kernelspecs(
    path: str = Query(...), host: RemoteJupyterHost = Depends(get_jupyter_host), roots: FileRoots = Depends(get_file_roots)
) -> KernelSpecList
```

<a id="interface-log"></a>

**`log`** · `src/backend/routes/jupyter.py:42` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-proxy_http"></a>

**`proxy_http`** · `src/backend/routes/jupyter.py:118-130` · function · ×0 files · ×0 uses

```python
async def proxy_http(path: str, request: Request, host: RemoteJupyterHost = Depends(get_jupyter_host)) -> Response
```

<a id="interface-proxy_websocket"></a>

**`proxy_websocket`** · `src/backend/routes/jupyter.py:134-153` · function · ×0 files · ×0 uses

```python
async def proxy_websocket(
    websocket: WebSocket,
    path: str,
    identity: RequestIdentity = Depends(get_request_identity),
    host: RemoteJupyterHost = Depends(get_jupyter_host),
) -> None
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/jupyter.py:44` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-shutdown_kernel"></a>

**`shutdown_kernel`** · `src/backend/routes/jupyter.py:91-95` · function · ×0 files · ×0 uses

```python
async def shutdown_kernel(
    path: str = Query(...), host: RemoteJupyterHost = Depends(get_jupyter_host), roots: FileRoots = Depends(get_file_roots)
) -> Response
```

<a id="interface-start_kernel"></a>

**`start_kernel`** · `src/backend/routes/jupyter.py:83-87` · function · ×0 files · ×0 uses

```python
async def start_kernel(
    req: StartKernelRequest, host: RemoteJupyterHost = Depends(get_jupyter_host), roots: FileRoots = Depends(get_file_roots)
) -> KernelRef
```
