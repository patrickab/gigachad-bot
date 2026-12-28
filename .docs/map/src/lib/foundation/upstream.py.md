# `src/lib/foundation/upstream.py`

Shared HTTP client for the backend's calls to other services such as genai-host, C4 and the repo-map explorer.

Each adapter to another service keeps its own address, while the kinds of failure, the answer validation and the base classes of answer models live here. The genai-host, C4 and repo-map adapters send through its client; the Jupyter adapter sends its requests itself. Routes can so turn these failures into a fitting HTTP answer without knowing which service failed.

Consumes:
- One environment variable per service for its base URL, with a default

Provides:
- JSON answers validated against the adapter's model
- Two base models that read camelCase or snake_case names and ignore unknown fields: one written in snake_case, one frozen and written in camelCase; generated answer models build on them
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
- A shape error names up to three faulty fields, because a union reports the fault of every member and the meant one need not come first
- The base URL is read from the environment on every request, so a changed variable takes effect without a new client
- The TLS context is shared because building one per client reloads the CA bundle each time
- A pooled client replaced for a new loop or transport is not closed here; only the current one is at shutdown
- Tests swap in a mock transport through the client's `transport` attribute
- The default timeout is 10 seconds; long calls must pass their own

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/backend/jupyter_service.py`](../../backend/jupyter_service.py.md)
- [`src/backend/preview_gate.py`](../../backend/preview_gate.py.md)
- [`src/backend/reverse_proxy.py`](../../backend/reverse_proxy.py.md)
- [`src/backend/routes/jupyter.py`](../../backend/routes/jupyter.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/backend/routes/plugins.py`](../../backend/routes/plugins.py.md)
- [`src/backend/routes/repo_map.py`](../../backend/routes/repo_map.py.md)
- [`src/backend/routes/terminal.py`](../../backend/routes/terminal.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/upstream.py`](../../backend/routes/upstream.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/content/c4_service.py`](../content/c4_service.py.md)
- [`src/lib/factory_client/factory_cli.py`](../factory_client/factory_cli.py.md)
- [`src/lib/factory_client/factory_workspaces.py`](../factory_client/factory_workspaces.py.md)
- [`src/lib/factory_client/mounted_repositories.py`](../factory_client/mounted_repositories.py.md)
- [`src/lib/host_programs/jupyter.py`](../host_programs/jupyter.py.md)
- [`src/lib/host_programs/jupyter_service.py`](../host_programs/jupyter_service.py.md)
- [`src/lib/host_programs/plugin_service.py`](../host_programs/plugin_service.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/login_sync.py`](../machine_sync/login_sync.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)
- [`src/lib/model_access/ollama_models.py`](../model_access/ollama_models.py.md)
- [`src/lib/model_access/pi_models.py`](../model_access/pi_models.py.md)
- [`src/lib/model_access/provider_usage.py`](../model_access/provider_usage.py.md)
- [`src/lib/threads/decision_asks.py`](../threads/decision_asks.py.md)
- [`src/lib/threads/engine.py`](../threads/engine.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)
- [`src/lib/threads/thread_workspaces.py`](../threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)
- [`src/lib/threads/workspace_reviews.py`](../threads/workspace_reviews.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UpstreamRequestFailed`](#interface-UpstreamRequestFailed) | class | ×19 | ×33 | The upstream service refused the request, `status` and `message` are its own. | `src/lib/foundation/upstream.py:29-34` |
| [`UpstreamUnavailable`](#interface-UpstreamUnavailable) | class | ×19 | ×31 | The upstream service does not answer. | `src/lib/foundation/upstream.py:21-22` |
| [`UpstreamContractError`](#interface-UpstreamContractError) | class | ×16 | ×26 | The upstream service answered in an unknown shape. | `src/lib/foundation/upstream.py:25-26` |
| [`tls_context`](#interface-tls_context) | function | ×4 | ×5 | The process's one TLS context. Building another reloads the CA bundle. | `src/lib/foundation/upstream.py:38-40` |
| [`UpstreamClient`](#interface-UpstreamClient) | class | ×3 | ×3 | One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout. | `src/lib/foundation/upstream.py:89-155` |
| [`error_message`](#interface-error_message) | function | ×3 | ×7 | The upstream's own error text: `detail` or `error` of a JSON body, else the body's start, else the status. | `src/lib/foundation/upstream.py:48-56` |
| [`forwardable_headers`](#interface-forwardable_headers) | function | ×3 | ×3 | *headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*. | `src/lib/foundation/upstream.py:59-62` |
| [`unreachable`](#interface-unreachable) | function | ×3 | ×5 | Report a failed HTTP exchange inside the block as `UpstreamUnavailable` naming *service*. | `src/lib/foundation/upstream.py:66-71` |
| [`validate_answer`](#interface-validate_answer) | function | ×3 | ×4 | *content* as *result*, `UpstreamContractError` naming *label*, *path* and the first bad field when it does not fit. | `src/lib/foundation/upstream.py:79-86` |
| [`TIMEOUT_SECONDS`](#interface-TIMEOUT_SECONDS) | constant | ×2 | ×7 |  | `src/lib/foundation/upstream.py:17` |
| [`upstream_url`](#interface-upstream_url) | function | ×1 | ×1 | Base URL from environment variable *env*, else *default*, without a trailing slash. | `src/lib/foundation/upstream.py:43-45` |
| [`HOP_BY_HOP_HEADERS`](#interface-HOP_BY_HOP_HEADERS) | constant | ×0 | ×0 |  | `src/lib/foundation/upstream.py:14-16` |
| [`close_clients`](#interface-close_clients) | function | ×0 | ×0 | Close the pooled connections of every `UpstreamClient`. | `src/lib/foundation/upstream.py:158-163` |

<a id="interface-UpstreamRequestFailed"></a>

**`UpstreamRequestFailed`** · `src/lib/foundation/upstream.py:29-34` · class · ×19 files · ×33 uses

```python
class UpstreamRequestFailed(Exception)
```

The upstream service refused the request, `status` and `message` are its own.

<a id="interface-UpstreamUnavailable"></a>

**`UpstreamUnavailable`** · `src/lib/foundation/upstream.py:21-22` · class · ×19 files · ×31 uses

```python
class UpstreamUnavailable(Exception)
```

The upstream service does not answer.

<a id="interface-UpstreamContractError"></a>

**`UpstreamContractError`** · `src/lib/foundation/upstream.py:25-26` · class · ×16 files · ×26 uses

```python
class UpstreamContractError(Exception)
```

The upstream service answered in an unknown shape.

<a id="interface-tls_context"></a>

**`tls_context`** · `src/lib/foundation/upstream.py:38-40` · function · ×4 files · ×5 uses

```python
def tls_context() -> ssl.SSLContext
```

The process's one TLS context. Building another reloads the CA bundle.

<a id="interface-UpstreamClient"></a>

**`UpstreamClient`** · `src/lib/foundation/upstream.py:89-155` · class · ×3 files · ×3 uses

```python
class UpstreamClient
```

One upstream service: its URL (from *env*, else *default*), its *label* in errors and its default timeout.

<a id="interface-error_message"></a>

**`error_message`** · `src/lib/foundation/upstream.py:48-56` · function · ×3 files · ×7 uses

```python
def error_message(response: httpx.Response) -> str
```

The upstream's own error text: `detail` or `error` of a JSON body, else the body's start, else the status.

<a id="interface-forwardable_headers"></a>

**`forwardable_headers`** · `src/lib/foundation/upstream.py:59-62` · function · ×3 files · ×3 uses

```python
def forwardable_headers(headers: Iterable[tuple[str, str]], dropped: frozenset[str] = frozenset()) -> list[tuple[str, str]]
```

*headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*.

<a id="interface-unreachable"></a>

**`unreachable`** · `src/lib/foundation/upstream.py:66-71` · function · ×3 files · ×5 uses

```python
def unreachable(service: str) -> Iterator[None]
```

Report a failed HTTP exchange inside the block as `UpstreamUnavailable` naming *service*.

<a id="interface-validate_answer"></a>

**`validate_answer`** · `src/lib/foundation/upstream.py:79-86` · function · ×3 files · ×4 uses

```python
def validate_answer[Result](result: type[Result], content: bytes, *, label: str, path: str) -> Result
```

*content* as *result*, `UpstreamContractError` naming *label*, *path* and the first bad field when it does not fit.

<a id="interface-TIMEOUT_SECONDS"></a>

**`TIMEOUT_SECONDS`** · `src/lib/foundation/upstream.py:17` · constant · ×2 files · ×7 uses

```python
TIMEOUT_SECONDS
```

<a id="interface-upstream_url"></a>

**`upstream_url`** · `src/lib/foundation/upstream.py:43-45` · function · ×1 files · ×1 uses

```python
def upstream_url(env: str, default: str) -> str
```

Base URL from environment variable *env*, else *default*, without a trailing slash.

<a id="interface-HOP_BY_HOP_HEADERS"></a>

**`HOP_BY_HOP_HEADERS`** · `src/lib/foundation/upstream.py:14-16` · constant · ×0 files · ×0 uses

```python
HOP_BY_HOP_HEADERS
```

<a id="interface-close_clients"></a>

**`close_clients`** · `src/lib/foundation/upstream.py:158-163` · function · ×0 files · ×0 uses

```python
async def close_clients() -> None
```

Close the pooled connections of every `UpstreamClient`.
