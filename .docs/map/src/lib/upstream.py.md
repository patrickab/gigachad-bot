# `src/lib/upstream.py`

Shared HTTP client for the backend's calls to other services such as genai-host, C4 and the repo-map explorer.

Each adapter to another service keeps its own address and answer models, while the kinds of failure and the answer validation are shared and live here. The C4 and repo-map adapters also send through it; the genai-host and Jupyter adapters send their requests themselves. Routes can so turn these failures into a fitting HTTP answer without knowing which service failed.

Consumes:
- One environment variable per service for its base URL, with a default

Provides:
- JSON answers validated against the adapter's model
- Three failures for the routes to map: unreachable (503), unknown answer shape (502), refusal with the service's own status and message
- Sending with the caller's request headers; a 304 is returned as an answer, not raised as a refusal
- Header filtering for proxied messages, without connection-specific fields
- Closing of all pooled connections at the app's shutdown

Invariants:
- Every client registers itself on creation so shutdown can close it
- A pooled HTTP client belongs to one event loop and one transport; a change of either builds a new one

State:
- Per service one pooled HTTP client, and one TLS context for the whole process

Facts:
- The base URL is read from the environment on every request, so a changed variable takes effect without a new client
- The TLS context is shared because building one per client reloads the CA bundle each time
- A pooled client replaced for a new loop or transport is not closed here; only the current one is at shutdown
- Tests swap in a mock transport through the client's `transport` attribute
- The default timeout is 10 seconds; long calls must pass their own

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/jupyter_service.py`](../backend/jupyter_service.py.md)
- [`src/backend/preview_gate.py`](../backend/preview_gate.py.md)
- [`src/backend/reverse_proxy.py`](../backend/reverse_proxy.py.md)
- [`src/backend/routes/jupyter.py`](../backend/routes/jupyter.py.md)
- [`src/backend/routes/models.py`](../backend/routes/models.py.md)
- [`src/backend/routes/plugins.py`](../backend/routes/plugins.py.md)
- [`src/backend/routes/repo_map.py`](../backend/routes/repo_map.py.md)
- [`src/backend/routes/terminal.py`](../backend/routes/terminal.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/upstream.py`](../backend/routes/upstream.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/backend/thread_feed.py`](../backend/thread_feed.py.md)
- [`src/lib/c4_service.py`](c4_service.py.md)
- [`src/lib/claude_accounts.py`](claude_accounts.py.md)
- [`src/lib/decision_asks.py`](decision_asks.py.md)
- [`src/lib/engine.py`](engine.py.md)
- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/factory_workspaces.py`](factory_workspaces.py.md)
- [`src/lib/genai_host.py`](genai_host.py.md)
- [`src/lib/jupyter.py`](jupyter.py.md)
- [`src/lib/jupyter_service.py`](jupyter_service.py.md)
- [`src/lib/login_sync.py`](login_sync.py.md)
- [`src/lib/ollama_models.py`](ollama_models.py.md)
- [`src/lib/pi_models.py`](pi_models.py.md)
- [`src/lib/plugin_service.py`](plugin_service.py.md)
- [`src/lib/provider_usage.py`](provider_usage.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/web_search.py`](web_search.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UpstreamUnavailable`](#interface-UpstreamUnavailable) | class | ×17 | ×27 | The upstream service does not answer. | `src/lib/upstream.py:25-26` |
| [`UpstreamRequestFailed`](#interface-UpstreamRequestFailed) | class | ×16 | ×30 | The upstream service refused the request, `status` and `message` are its own. | `src/lib/upstream.py:33-38` |
| [`UpstreamContractError`](#interface-UpstreamContractError) | class | ×13 | ×22 | The upstream service answered with a shape the adapter does not know. | `src/lib/upstream.py:29-30` |
| [`tls_context`](#interface-tls_context) | function | ×5 | ×5 | The one TLS context of the process: building one per client reloads the CA bundle each time. | `src/lib/upstream.py:42-44` |
| [`UpstreamClient`](#interface-UpstreamClient) | class | ×3 | ×3 | One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout. | `src/lib/upstream.py:93-159` |
| [`error_message`](#interface-error_message) | function | ×3 | ×7 | The upstream's own error text: `detail` or `error` of a JSON body, else the body's start, else the status. | `src/lib/upstream.py:52-60` |
| [`forwardable_headers`](#interface-forwardable_headers) | function | ×3 | ×3 | *headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*. | `src/lib/upstream.py:63-66` |
| [`unreachable`](#interface-unreachable) | function | ×3 | ×5 | Report a failed HTTP exchange inside the block as `UpstreamUnavailable` naming *service*. | `src/lib/upstream.py:70-75` |
| [`validate_answer`](#interface-validate_answer) | function | ×3 | ×4 | The JSON *content* of *label*'s answer to *path* as *result*, `UpstreamContractError` naming the first bad field… | `src/lib/upstream.py:83-90` |
| [`TIMEOUT_SECONDS`](#interface-TIMEOUT_SECONDS) | constant | ×2 | ×7 |  | `src/lib/upstream.py:21` |
| [`upstream_url`](#interface-upstream_url) | function | ×1 | ×1 | Base URL from environment variable *env*, else *default*, without a trailing slash. | `src/lib/upstream.py:47-49` |
| [`HOP_BY_HOP_HEADERS`](#interface-HOP_BY_HOP_HEADERS) | constant | ×0 | ×0 |  | `src/lib/upstream.py:18-20` |
| [`close_clients`](#interface-close_clients) | function | ×0 | ×0 | Close the pooled connections of every `UpstreamClient` (the app's shutdown). | `src/lib/upstream.py:162-167` |

<a id="interface-UpstreamUnavailable"></a>

**`UpstreamUnavailable`** · `src/lib/upstream.py:25-26` · class · ×17 files · ×27 uses

```python
class UpstreamUnavailable(Exception)
```

The upstream service does not answer.

<a id="interface-UpstreamRequestFailed"></a>

**`UpstreamRequestFailed`** · `src/lib/upstream.py:33-38` · class · ×16 files · ×30 uses

```python
class UpstreamRequestFailed(Exception)
```

The upstream service refused the request, `status` and `message` are its own.

<a id="interface-UpstreamContractError"></a>

**`UpstreamContractError`** · `src/lib/upstream.py:29-30` · class · ×13 files · ×22 uses

```python
class UpstreamContractError(Exception)
```

The upstream service answered with a shape the adapter does not know.

<a id="interface-tls_context"></a>

**`tls_context`** · `src/lib/upstream.py:42-44` · function · ×5 files · ×5 uses

```python
def tls_context() -> ssl.SSLContext
```

The one TLS context of the process: building one per client reloads the CA bundle each time.

<a id="interface-UpstreamClient"></a>

**`UpstreamClient`** · `src/lib/upstream.py:93-159` · class · ×3 files · ×3 uses

```python
class UpstreamClient
```

One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout.

<a id="interface-error_message"></a>

**`error_message`** · `src/lib/upstream.py:52-60` · function · ×3 files · ×7 uses

```python
def error_message(response: httpx.Response) -> str
```

The upstream's own error text: `detail` or `error` of a JSON body, else the body's start, else the status.

<a id="interface-forwardable_headers"></a>

**`forwardable_headers`** · `src/lib/upstream.py:63-66` · function · ×3 files · ×3 uses

```python
def forwardable_headers(headers: Iterable[tuple[str, str]], dropped: frozenset[str] = frozenset()) -> list[tuple[str, str]]
```

*headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*.

<a id="interface-unreachable"></a>

**`unreachable`** · `src/lib/upstream.py:70-75` · function · ×3 files · ×5 uses

```python
def unreachable(service: str) -> Iterator[None]
```

Report a failed HTTP exchange inside the block as `UpstreamUnavailable` naming *service*.

<a id="interface-validate_answer"></a>

**`validate_answer`** · `src/lib/upstream.py:83-90` · function · ×3 files · ×4 uses

```python
def validate_answer[Result](result: type[Result], content: bytes, *, label: str, path: str) -> Result
```

The JSON *content* of *label*'s answer to *path* as *result*, `UpstreamContractError` naming the first bad field otherwise.

<a id="interface-TIMEOUT_SECONDS"></a>

**`TIMEOUT_SECONDS`** · `src/lib/upstream.py:21` · constant · ×2 files · ×7 uses

```python
TIMEOUT_SECONDS
```

<a id="interface-upstream_url"></a>

**`upstream_url`** · `src/lib/upstream.py:47-49` · function · ×1 files · ×1 uses

```python
def upstream_url(env: str, default: str) -> str
```

Base URL from environment variable *env*, else *default*, without a trailing slash.

<a id="interface-HOP_BY_HOP_HEADERS"></a>

**`HOP_BY_HOP_HEADERS`** · `src/lib/upstream.py:18-20` · constant · ×0 files · ×0 uses

```python
HOP_BY_HOP_HEADERS
```

<a id="interface-close_clients"></a>

**`close_clients`** · `src/lib/upstream.py:162-167` · function · ×0 files · ×0 uses

```python
async def close_clients() -> None
```

Close the pooled connections of every `UpstreamClient` (the app's shutdown).
