# `src/lib/host_programs/jupyter.py`

Runs a private Jupyter Server with one kernel per notebook and limits what the browser may reach on it.

The notebook editor needs kernels to execute cells, but the browser must neither hold the server's credentials nor start programs as it likes. This host starts the server on demand, picks kernels (also from the `.venv` folders around a notebook) and forwards the browser's HTTP and WebSocket traffic with its own token.

Consumes:
- `jupyter_server`, started with the backend's own Python interpreter
- `.venv` folders of the notebook's folder and its ancestors up to `$HOME`, as extra kernelspecs
- `uv`, to install `ipykernel` into a `.venv` that lacks it when a kernel is started there
- The folder `GIGACHAD_JUPYTER_HOME` or `~/.local/share/gigachad-bot/jupyter`, for written kernelspecs and `server.log`

Provides:
- Kernelspecs and a default per notebook: the one saved in the notebook if known, else the nearest `.venv`, else `python3`, else the server's default
- One kernel per notebook path: reused while running under the same kernelspec, replaced otherwise; follows renames and is shut down by file or folder
- Checks of which paths, methods and session requests the browser may use, and a proxy that swaps the browser's credentials for the server token
- Errors as upstream exceptions, among them 404 for a path that is not an absolute `.ipynb`

Invariants:
- The path allowlist and the write list are a security boundary: the browser must not start kernels (no `POST api/kernels`)
- A browser session may only name a kernel this host started for a notebook
- The token reaches the server on stdin, not in argv or environment, because kernels could read those; the runtime files holding it are deleted once the port is read

State:
- The server process and the notebook-to-kernel map live in memory; a dead or stopped server forgets the kernels
- Kernelspecs for `.venv`s are written under the home folder's `data/kernels` and left out of the server-discovered list

Facts:
- The two forwarding methods do not check the path or method themselves: the caller has to
- Kernels start with SIGINT ignored until ipykernel handles it, since one during its native imports segfaults the kernel
- On Linux kernels die with the server and the server ends when the backend dies, even after `kill -9`
- Idle kernels with no connected browser tab are culled after two hours
- Listing kernelspecs looks for `ipykernel` as a file, so it never runs a venv's Python

## Directory

- [`src/lib/host_programs/`](../host_programs.md)

## Imports

- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)
- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`src/backend/jupyter_service.py`](../../backend/jupyter_service.py.md)
- [`src/backend/routes/jupyter.py`](../../backend/routes/jupyter.py.md)
- [`src/lib/host_programs/jupyter_service.py`](jupyter_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KernelRef`](#interface-KernelRef) | class | ×3 | ×6 |  | `src/lib/host_programs/jupyter.py:127-129` |
| [`KernelSpecList`](#interface-KernelSpecList) | class | ×3 | ×6 |  | `src/lib/host_programs/jupyter.py:122-124` |
| [`JupyterHost`](#interface-JupyterHost) | class | ×2 | ×3 | The Jupyter Server and the kernels of the notebooks, safe to call from any thread. | `src/lib/host_programs/jupyter.py:261-616` |
| [`browser_request_headers`](#interface-browser_request_headers) | function | ×1 | ×1 | Drop hop-by-hop fields and the browser's credentials from its request *headers*. | `src/lib/host_programs/jupyter.py:212-214` |
| [`websocket_subprotocols`](#interface-websocket_subprotocols) | function | ×1 | ×1 | *names* as a WebSocket client takes them, None for none. | `src/lib/host_programs/jupyter.py:619-623` |
| [`APP_KERNELSPEC`](#interface-APP_KERNELSPEC) | constant | ×0 | ×0 |  | `src/lib/host_programs/jupyter.py:48` |
| [`BASE_URL`](#interface-BASE_URL) | constant | ×0 | ×0 |  | `src/lib/host_programs/jupyter.py:47` |
| [`KernelSpecInfo`](#interface-KernelSpecInfo) | class | ×0 | ×0 |  | `src/lib/host_programs/jupyter.py:115-119` |
| [`allows_method`](#interface-allows_method) | function | ×0 | ×0 | Whether the browser may send *method* to a proxied *path*: reads anywhere, changes only where listed. | `src/lib/host_programs/jupyter.py:207-209` |
| [`drops_response_header`](#interface-drops_response_header) | function | ×0 | ×0 | Whether the proxy withholds the server's response header *name* (lowercase) from the browser. | `src/lib/host_programs/jupyter.py:217-219` |
| [`host`](#interface-host) | function | ×0 | ×0 | The process-wide `JupyterHost`, stopped at exit. | `src/lib/host_programs/jupyter.py:630-637` |
| [`is_proxied_path`](#interface-is_proxied_path) | function | ×0 | ×0 | Whether the browser may reach the decoded upstream *path* below the server's base URL. | `src/lib/host_programs/jupyter.py:195-199` |
| [`jupyter_home`](#interface-jupyter_home) | function | ×0 | ×0 | The server's folder, `GIGACHAD_JUPYTER_HOME` or below `~/.local/share/gigachad-bot`. | `src/lib/host_programs/jupyter.py:179-182` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_programs/jupyter.py:45` |
| [`notebook_path`](#interface-notebook_path) | function | ×0 | ×0 | Resolve *path*, a 404 `UpstreamRequestFailed` unless it is an absolute `.ipynb` path. | `src/lib/host_programs/jupyter.py:185-192` |
| [`shutdown`](#interface-shutdown) | function | ×0 | ×0 | Stop the server with its kernels and close the proxy's client. | `src/lib/host_programs/jupyter.py:640-646` |

<a id="interface-KernelRef"></a>

**`KernelRef`** · `src/lib/host_programs/jupyter.py:127-129` · class · ×3 files · ×6 uses

```python
class KernelRef(BaseModel)
```

<a id="interface-KernelSpecList"></a>

**`KernelSpecList`** · `src/lib/host_programs/jupyter.py:122-124` · class · ×3 files · ×6 uses

```python
class KernelSpecList(BaseModel)
```

<a id="interface-JupyterHost"></a>

**`JupyterHost`** · `src/lib/host_programs/jupyter.py:261-616` · class · ×2 files · ×3 uses

```python
class JupyterHost
```

The Jupyter Server and the kernels of the notebooks, safe to call from any thread.

<a id="interface-browser_request_headers"></a>

**`browser_request_headers`** · `src/lib/host_programs/jupyter.py:212-214` · function · ×1 files · ×1 uses

```python
def browser_request_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]
```

Drop hop-by-hop fields and the browser's credentials from its request *headers*.

<a id="interface-websocket_subprotocols"></a>

**`websocket_subprotocols`** · `src/lib/host_programs/jupyter.py:619-623` · function · ×1 files · ×1 uses

```python
def websocket_subprotocols(names: Sequence[str]) -> list[Subprotocol] | None
```

*names* as a WebSocket client takes them, None for none.

<a id="interface-APP_KERNELSPEC"></a>

**`APP_KERNELSPEC`** · `src/lib/host_programs/jupyter.py:48` · constant · ×0 files · ×0 uses

```python
APP_KERNELSPEC
```

<a id="interface-BASE_URL"></a>

**`BASE_URL`** · `src/lib/host_programs/jupyter.py:47` · constant · ×0 files · ×0 uses

```python
BASE_URL
```

<a id="interface-KernelSpecInfo"></a>

**`KernelSpecInfo`** · `src/lib/host_programs/jupyter.py:115-119` · class · ×0 files · ×0 uses

```python
class KernelSpecInfo(BaseModel)
```

<a id="interface-allows_method"></a>

**`allows_method`** · `src/lib/host_programs/jupyter.py:207-209` · function · ×0 files · ×0 uses

```python
def allows_method(method: str, path: str) -> bool
```

Whether the browser may send *method* to a proxied *path*: reads anywhere, changes only where listed.

<a id="interface-drops_response_header"></a>

**`drops_response_header`** · `src/lib/host_programs/jupyter.py:217-219` · function · ×0 files · ×0 uses

```python
def drops_response_header(name: str) -> bool
```

Whether the proxy withholds the server's response header *name* (lowercase) from the browser.

<a id="interface-host"></a>

**`host`** · `src/lib/host_programs/jupyter.py:630-637` · function · ×0 files · ×0 uses

```python
def host() -> JupyterHost
```

The process-wide `JupyterHost`, stopped at exit.

<a id="interface-is_proxied_path"></a>

**`is_proxied_path`** · `src/lib/host_programs/jupyter.py:195-199` · function · ×0 files · ×0 uses

```python
def is_proxied_path(path: str) -> bool
```

Whether the browser may reach the decoded upstream *path* below the server's base URL.

<a id="interface-jupyter_home"></a>

**`jupyter_home`** · `src/lib/host_programs/jupyter.py:179-182` · function · ×0 files · ×0 uses

```python
def jupyter_home() -> Path
```

The server's folder, `GIGACHAD_JUPYTER_HOME` or below `~/.local/share/gigachad-bot`.

<a id="interface-log"></a>

**`log`** · `src/lib/host_programs/jupyter.py:45` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-notebook_path"></a>

**`notebook_path`** · `src/lib/host_programs/jupyter.py:185-192` · function · ×0 files · ×0 uses

```python
def notebook_path(path: str) -> Path
```

Resolve *path*, a 404 `UpstreamRequestFailed` unless it is an absolute `.ipynb` path.

<a id="interface-shutdown"></a>

**`shutdown`** · `src/lib/host_programs/jupyter.py:640-646` · function · ×0 files · ×0 uses

```python
async def shutdown() -> None
```

Stop the server with its kernels and close the proxy's client.
