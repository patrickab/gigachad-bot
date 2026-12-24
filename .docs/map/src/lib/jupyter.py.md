# `src/lib/jupyter.py`

Runs a private Jupyter Server with one kernel per notebook and controls what the browser may reach of it.
Entry: Notebook kernels: the host object the Jupyter service process runs

Notebooks in the app need Python kernels on the host. This starts and supervises the server that runs them, offers the right Python environments for a notebook, and forwards the browser's traffic without exposing the server's token or port. It runs in the separate Jupyter service process; the web backend's workers talk to that service.

Consumes:
- `jupyter_server` from the app's own Python environment, started as a child process on a free loopback port
- `.venv` folders beside the notebook and in its ancestors up to home
- `uv`, to install `ipykernel` into an environment that lacks it

Provides:
- The kernels a notebook can use with a default: the one named in the notebook when it is among them, else the nearest `.venv`, else the app's
- Starting, reusing, moving and ending the kernel of a notebook path
- The allow-lists of paths, methods and session bodies for the browser's proxied traffic, and the proxy connections

Invariants:
- At most one kernel is mapped to a resolved notebook path, and the proxy refuses `POST api/kernels` and sessions that name a kernel missing from that map
- The server's token never reaches the browser, the environment, the command line or a lasting file
- The server ends with its parent process, and its kernels end with the server on Linux

State:
- In memory: the server process, its token and the map from notebook path to kernel; all are lost when the server dies
- On disk below the Jupyter home: generated kernelspecs and `server.log`, private to the user

Facts:
- The token is passed on stdin because kernels inherit the environment and run as the same user
- The server's info file holds the token, so it is deleted right after the port is read from it
- On Linux, kernels start with SIGINT ignored: an interrupt while native modules load crashes them
- Listing kernels never runs an environment's Python; `ipykernel` is only looked up as a file
- A first kernel start can take minutes, because the server start and an `ipykernel` install run inside it
- Kernels with no connected browser are shut down after two idle hours, so a page reload can reattach
- Changing which routes the browser needs means editing the allow-lists here, anything unlisted is refused

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/atomic_write.py`](atomic_write.py.md)
- [`src/lib/process_owner.py`](process_owner.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/jupyter_service.py`](../backend/jupyter_service.py.md)
- [`src/backend/routes/jupyter.py`](../backend/routes/jupyter.py.md)
- [`src/lib/jupyter_service.py`](jupyter_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KernelRef`](#interface-KernelRef) | class | ×3 | ×6 |  | `src/lib/jupyter.py:149-151` |
| [`KernelSpecList`](#interface-KernelSpecList) | class | ×3 | ×6 |  | `src/lib/jupyter.py:144-146` |
| [`JupyterHost`](#interface-JupyterHost) | class | ×1 | ×2 | The server process and the kernels it runs for notebooks, safe to call from any thread. | `src/lib/jupyter.py:283-651` |
| [`browser_request_headers`](#interface-browser_request_headers) | function | ×1 | ×1 | The browser's request *headers* that go on upstream: without hop-by-hop fields and the browser's own credentials. | `src/lib/jupyter.py:234-236` |
| [`APP_KERNELSPEC`](#interface-APP_KERNELSPEC) | constant | ×0 | ×0 |  | `src/lib/jupyter.py:67` |
| [`BASE_URL`](#interface-BASE_URL) | constant | ×0 | ×0 |  | `src/lib/jupyter.py:66` |
| [`KernelSpecInfo`](#interface-KernelSpecInfo) | class | ×0 | ×0 |  | `src/lib/jupyter.py:137-141` |
| [`allows_method`](#interface-allows_method) | function | ×0 | ×0 | Whether the browser may send *method* to the proxied upstream *path*: reads anywhere, changes only where listed. | `src/lib/jupyter.py:229-231` |
| [`drops_response_header`](#interface-drops_response_header) | function | ×0 | ×0 | Whether the server's response header *name* (lowercase) stays with the proxy: cookies and CORS fields, not its CSP. | `src/lib/jupyter.py:239-241` |
| [`host`](#interface-host) | function | ×0 | ×0 | The process-wide `JupyterHost`, used only by the Jupyter service (`backend.jupyter_service`). | `src/lib/jupyter.py:658-665` |
| [`is_proxied_path`](#interface-is_proxied_path) | function | ×0 | ×0 | Whether the upstream *path* (below the server's base URL, decoded) is one the browser may reach. | `src/lib/jupyter.py:217-221` |
| [`jupyter_home`](#interface-jupyter_home) | function | ×0 | ×0 | Where the server keeps its files, `GIGACHAD_JUPYTER_HOME` or below `~/.local/share/gigachad-bot`. | `src/lib/jupyter.py:201-204` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/jupyter.py:64` |
| [`notebook_path`](#interface-notebook_path) | function | ×0 | ×0 | *path* as the key of a notebook: absolute with symlinks resolved, a 404 `UpstreamRequestFailed` for anything else. | `src/lib/jupyter.py:207-214` |
| [`shutdown`](#interface-shutdown) | function | ×0 | ×0 | Stop the server (and the kernels) and close the proxy client, for the end of the Jupyter service. | `src/lib/jupyter.py:668-674` |

<a id="interface-KernelRef"></a>

**`KernelRef`** · `src/lib/jupyter.py:149-151` · class · ×3 files · ×6 uses

```python
class KernelRef(BaseModel)
```

<a id="interface-KernelSpecList"></a>

**`KernelSpecList`** · `src/lib/jupyter.py:144-146` · class · ×3 files · ×6 uses

```python
class KernelSpecList(BaseModel)
```

<a id="interface-JupyterHost"></a>

**`JupyterHost`** · `src/lib/jupyter.py:283-651` · class · ×1 files · ×2 uses

```python
class JupyterHost
```

The server process and the kernels it runs for notebooks, safe to call from any thread.

<a id="interface-browser_request_headers"></a>

**`browser_request_headers`** · `src/lib/jupyter.py:234-236` · function · ×1 files · ×1 uses

```python
def browser_request_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]
```

The browser's request *headers* that go on upstream: without hop-by-hop fields and the browser's own credentials.

<a id="interface-APP_KERNELSPEC"></a>

**`APP_KERNELSPEC`** · `src/lib/jupyter.py:67` · constant · ×0 files · ×0 uses

```python
APP_KERNELSPEC
```

<a id="interface-BASE_URL"></a>

**`BASE_URL`** · `src/lib/jupyter.py:66` · constant · ×0 files · ×0 uses

```python
BASE_URL
```

<a id="interface-KernelSpecInfo"></a>

**`KernelSpecInfo`** · `src/lib/jupyter.py:137-141` · class · ×0 files · ×0 uses

```python
class KernelSpecInfo(BaseModel)
```

<a id="interface-allows_method"></a>

**`allows_method`** · `src/lib/jupyter.py:229-231` · function · ×0 files · ×0 uses

```python
def allows_method(method: str, path: str) -> bool
```

Whether the browser may send *method* to the proxied upstream *path*: reads anywhere, changes only where listed.

<a id="interface-drops_response_header"></a>

**`drops_response_header`** · `src/lib/jupyter.py:239-241` · function · ×0 files · ×0 uses

```python
def drops_response_header(name: str) -> bool
```

Whether the server's response header *name* (lowercase) stays with the proxy: cookies and CORS fields, not its CSP.

<a id="interface-host"></a>

**`host`** · `src/lib/jupyter.py:658-665` · function · ×0 files · ×0 uses

```python
def host() -> JupyterHost
```

The process-wide `JupyterHost`, used only by the Jupyter service (`backend.jupyter_service`).

<a id="interface-is_proxied_path"></a>

**`is_proxied_path`** · `src/lib/jupyter.py:217-221` · function · ×0 files · ×0 uses

```python
def is_proxied_path(path: str) -> bool
```

Whether the upstream *path* (below the server's base URL, decoded) is one the browser may reach.

<a id="interface-jupyter_home"></a>

**`jupyter_home`** · `src/lib/jupyter.py:201-204` · function · ×0 files · ×0 uses

```python
def jupyter_home() -> Path
```

Where the server keeps its files, `GIGACHAD_JUPYTER_HOME` or below `~/.local/share/gigachad-bot`.

<a id="interface-log"></a>

**`log`** · `src/lib/jupyter.py:64` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-notebook_path"></a>

**`notebook_path`** · `src/lib/jupyter.py:207-214` · function · ×0 files · ×0 uses

```python
def notebook_path(path: str) -> Path
```

*path* as the key of a notebook: absolute with symlinks resolved, a 404 `UpstreamRequestFailed` for anything else.

<a id="interface-shutdown"></a>

**`shutdown`** · `src/lib/jupyter.py:668-674` · function · ×0 files · ×0 uses

```python
async def shutdown() -> None
```

Stop the server (and the kernels) and close the proxy client, for the end of the Jupyter service.
