# `src/lib/host_programs/jupyter.py`

Runs a private Jupyter Server with one kernel per notebook and limits what the browser may reach.

Consumes:
- `jupyter_server` from the app venv, and project `.venv` folders

Provides:
- Kernelspecs, kernels by notebook path, and a filtered proxy that keeps the token server-side

Invariants:
- The token never enters argv, the environment or a file kernels can read

Facts:
- Kernels start with SIGINT ignored: a SIGINT during native imports crashes them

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
| [`KernelRef`](#interface-KernelRef) | class | ×3 | ×6 |  | `src/lib/host_programs/jupyter.py:150-152` |
| [`KernelSpecList`](#interface-KernelSpecList) | class | ×3 | ×6 |  | `src/lib/host_programs/jupyter.py:145-147` |
| [`JupyterHost`](#interface-JupyterHost) | class | ×1 | ×2 | The server process and the kernels it runs for notebooks, safe to call from any thread. | `src/lib/host_programs/jupyter.py:284-652` |
| [`browser_request_headers`](#interface-browser_request_headers) | function | ×1 | ×1 | The browser's request *headers* that go on upstream: without hop-by-hop fields and the browser's own credentials. | `src/lib/host_programs/jupyter.py:235-237` |
| [`APP_KERNELSPEC`](#interface-APP_KERNELSPEC) | constant | ×0 | ×0 |  | `src/lib/host_programs/jupyter.py:67` |
| [`BASE_URL`](#interface-BASE_URL) | constant | ×0 | ×0 |  | `src/lib/host_programs/jupyter.py:66` |
| [`KernelSpecInfo`](#interface-KernelSpecInfo) | class | ×0 | ×0 |  | `src/lib/host_programs/jupyter.py:138-142` |
| [`allows_method`](#interface-allows_method) | function | ×0 | ×0 | Whether the browser may send *method* to the proxied upstream *path*: reads anywhere, changes only where listed. | `src/lib/host_programs/jupyter.py:230-232` |
| [`drops_response_header`](#interface-drops_response_header) | function | ×0 | ×0 | Whether the server's response header *name* (lowercase) stays with the proxy: cookies and CORS fields, not its CSP. | `src/lib/host_programs/jupyter.py:240-242` |
| [`host`](#interface-host) | function | ×0 | ×0 | The process-wide `JupyterHost`, used only by the Jupyter service (`backend.jupyter_service`). | `src/lib/host_programs/jupyter.py:659-666` |
| [`is_proxied_path`](#interface-is_proxied_path) | function | ×0 | ×0 | Whether the upstream *path* (below the server's base URL, decoded) is one the browser may reach. | `src/lib/host_programs/jupyter.py:218-222` |
| [`jupyter_home`](#interface-jupyter_home) | function | ×0 | ×0 | Where the server keeps its files, `GIGACHAD_JUPYTER_HOME` or below `~/.local/share/gigachad-bot`. | `src/lib/host_programs/jupyter.py:202-205` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_programs/jupyter.py:64` |
| [`notebook_path`](#interface-notebook_path) | function | ×0 | ×0 | *path* as the key of a notebook: absolute with symlinks resolved, a 404 `UpstreamRequestFailed` for anything else. | `src/lib/host_programs/jupyter.py:208-215` |
| [`shutdown`](#interface-shutdown) | function | ×0 | ×0 | Stop the server (and the kernels) and close the proxy client, for the end of the Jupyter service. | `src/lib/host_programs/jupyter.py:669-675` |

<a id="interface-KernelRef"></a>

**`KernelRef`** · `src/lib/host_programs/jupyter.py:150-152` · class · ×3 files · ×6 uses

```python
class KernelRef(BaseModel)
```

<a id="interface-KernelSpecList"></a>

**`KernelSpecList`** · `src/lib/host_programs/jupyter.py:145-147` · class · ×3 files · ×6 uses

```python
class KernelSpecList(BaseModel)
```

<a id="interface-JupyterHost"></a>

**`JupyterHost`** · `src/lib/host_programs/jupyter.py:284-652` · class · ×1 files · ×2 uses

```python
class JupyterHost
```

The server process and the kernels it runs for notebooks, safe to call from any thread.

<a id="interface-browser_request_headers"></a>

**`browser_request_headers`** · `src/lib/host_programs/jupyter.py:235-237` · function · ×1 files · ×1 uses

```python
def browser_request_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]
```

The browser's request *headers* that go on upstream: without hop-by-hop fields and the browser's own credentials.

<a id="interface-APP_KERNELSPEC"></a>

**`APP_KERNELSPEC`** · `src/lib/host_programs/jupyter.py:67` · constant · ×0 files · ×0 uses

```python
APP_KERNELSPEC
```

<a id="interface-BASE_URL"></a>

**`BASE_URL`** · `src/lib/host_programs/jupyter.py:66` · constant · ×0 files · ×0 uses

```python
BASE_URL
```

<a id="interface-KernelSpecInfo"></a>

**`KernelSpecInfo`** · `src/lib/host_programs/jupyter.py:138-142` · class · ×0 files · ×0 uses

```python
class KernelSpecInfo(BaseModel)
```

<a id="interface-allows_method"></a>

**`allows_method`** · `src/lib/host_programs/jupyter.py:230-232` · function · ×0 files · ×0 uses

```python
def allows_method(method: str, path: str) -> bool
```

Whether the browser may send *method* to the proxied upstream *path*: reads anywhere, changes only where listed.

<a id="interface-drops_response_header"></a>

**`drops_response_header`** · `src/lib/host_programs/jupyter.py:240-242` · function · ×0 files · ×0 uses

```python
def drops_response_header(name: str) -> bool
```

Whether the server's response header *name* (lowercase) stays with the proxy: cookies and CORS fields, not its CSP.

<a id="interface-host"></a>

**`host`** · `src/lib/host_programs/jupyter.py:659-666` · function · ×0 files · ×0 uses

```python
def host() -> JupyterHost
```

The process-wide `JupyterHost`, used only by the Jupyter service (`backend.jupyter_service`).

<a id="interface-is_proxied_path"></a>

**`is_proxied_path`** · `src/lib/host_programs/jupyter.py:218-222` · function · ×0 files · ×0 uses

```python
def is_proxied_path(path: str) -> bool
```

Whether the upstream *path* (below the server's base URL, decoded) is one the browser may reach.

<a id="interface-jupyter_home"></a>

**`jupyter_home`** · `src/lib/host_programs/jupyter.py:202-205` · function · ×0 files · ×0 uses

```python
def jupyter_home() -> Path
```

Where the server keeps its files, `GIGACHAD_JUPYTER_HOME` or below `~/.local/share/gigachad-bot`.

<a id="interface-log"></a>

**`log`** · `src/lib/host_programs/jupyter.py:64` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-notebook_path"></a>

**`notebook_path`** · `src/lib/host_programs/jupyter.py:208-215` · function · ×0 files · ×0 uses

```python
def notebook_path(path: str) -> Path
```

*path* as the key of a notebook: absolute with symlinks resolved, a 404 `UpstreamRequestFailed` for anything else.

<a id="interface-shutdown"></a>

**`shutdown`** · `src/lib/host_programs/jupyter.py:669-675` · function · ×0 files · ×0 uses

```python
async def shutdown() -> None
```

Stop the server (and the kernels) and close the proxy client, for the end of the Jupyter service.
