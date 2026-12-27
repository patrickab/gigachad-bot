# `src/backend/http_plumbing.py`

Shared HTTP helpers of the backend: error mapping, event streams, image decoding, content policy, caching, compression.

Routes use it to turn library errors into HTTP answers and to stream model output to the browser. Its middleware wraps the whole app, so that JSON and text answers are compressed and revalidated without each route doing it.

Consumes:
- Model output streamed by the completion library
- sse-starlette closing the body generator when the client leaves
- uvicorn's websocket module, in which the socket compression factory is replaced by name

Provides:
- Completion and tool event streams that end with `done`, or with `error` when the turn failed; long-lived change streams send neither
- A client that leaves a completion or tool stream ends the model call and the tool behind it
- Middleware that inflates gzip request bodies, compresses whole JSON and text answers from 1 KB with brotli, else gzip, as the client accepts, and adds ETag and 304 to those that answer a GET; a route's own weak ETag is kept in place of the body's
- The choice of encoding from `Accept-Encoding`, also used for the static frontend files
- WebSocket compression against the last 32 KB sent instead of uvicorn's fixed 4 KB
- The one sandbox policy for user files served on the API origin, used by the file viewer, asset and share-link routes
- A route class that answers a malformed request with a fixed 422, without FastAPI's echo of the input, for secrets and for values the echo cannot write as JSON

Invariants:
- Streams, byte ranges and answers with their own strong ETag or encoding pass the middleware untouched
- A route's weak ETag must stand for the content in any encoding, since the middleware compresses that body
- An inflated request body is limited to 512 MB, since a few KB of gzip could otherwise expand without limit

Facts:
- FastAPI's default 422 echoes the input, so a NaN or Infinity in a request body fails with 500 on a router without the unquoted route class
- PDFs are exempt from the sandbox policy: browsers refuse to show them in a sandboxed document
- The shared 304 answer carries no content policy: a route serving user files adds it itself
- Completion and tool event streams send `X-Accel-Buffering: no` and `no-transform`: some proxies otherwise hold a small reply back until it is complete
- A failure during a completion or tool stream arrives as an `error` event, because the status 200 is already sent
- An event stream cut by a backend shutdown ends cleanly with neither `done` nor `error`: sse-starlette cancels it and closes the body, so a reader must take the missing `done` as a cut
- Bodies from 256 KB are hashed and compressed in a thread so that running streams do not stall
- Brotli runs at quality 5 and comes first when the client accepts both; browsers offer it only over HTTPS and on localhost, so plain HTTP gets gzip
- Gzip level 1 is deliberate: level 6 takes several times as long for little gain
- Error rules match in order, so a subclass must come before its base class

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/lib/model_access/completions.py`](../lib/model_access/completions.py.md)

## Imported by

- [`src/backend/plugin_service.py`](plugin_service.py.md)
- [`src/backend/routes/architecture.py`](routes/architecture.py.md)
- [`src/backend/routes/assets.py`](routes/assets.py.md)
- [`src/backend/routes/canvases.py`](routes/canvases.py.md)
- [`src/backend/routes/chat.py`](routes/chat.py.md)
- [`src/backend/routes/deps.py`](routes/deps.py.md)
- [`src/backend/routes/documents.py`](routes/documents.py.md)
- [`src/backend/routes/factory.py`](routes/factory.py.md)
- [`src/backend/routes/factory_preview.py`](routes/factory_preview.py.md)
- [`src/backend/routes/file_attach.py`](routes/file_attach.py.md)
- [`src/backend/routes/file_git.py`](routes/file_git.py.md)
- [`src/backend/routes/file_roots.py`](routes/file_roots.py.md)
- [`src/backend/routes/files.py`](routes/files.py.md)
- [`src/backend/routes/fileviewer.py`](routes/fileviewer.py.md)
- [`src/backend/routes/histories.py`](routes/histories.py.md)
- [`src/backend/routes/latex.py`](routes/latex.py.md)
- [`src/backend/routes/library.py`](routes/library.py.md)
- [`src/backend/routes/logins.py`](routes/logins.py.md)
- [`src/backend/routes/machines.py`](routes/machines.py.md)
- [`src/backend/routes/models.py`](routes/models.py.md)
- [`src/backend/routes/ocr.py`](routes/ocr.py.md)
- [`src/backend/routes/perf.py`](routes/perf.py.md)
- [`src/backend/routes/pi.py`](routes/pi.py.md)
- [`src/backend/routes/plugins.py`](routes/plugins.py.md)
- [`src/backend/routes/projects.py`](routes/projects.py.md)
- [`src/backend/routes/scheduled_tasks.py`](routes/scheduled_tasks.py.md)
- [`src/backend/routes/share_links.py`](routes/share_links.py.md)
- [`src/backend/routes/sync.py`](routes/sync.py.md)
- [`src/backend/routes/thread_workspace.py`](routes/thread_workspace.py.md)
- [`src/backend/routes/threads.py`](routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](routes/tool_server.py.md)
- [`src/backend/routes/workbench.py`](routes/workbench.py.md)
- [`src/backend/server.py`](server.py.md)
- [`src/backend/ui.py`](ui.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`http_errors`](#interface-http_errors) | function | ×28 | ×149 | Re-raise as `HTTPException` per the first matching `(exception, status, detail)` rule, a `None` detail uses `str(exc)`. | `src/backend/http_plumbing.py:33-41` |
| [`content_policy`](#interface-content_policy) | function | ×3 | ×5 | User bytes render on the API origin, so they are sandboxed: HTML or SVG among them cannot run script there. | `src/backend/http_plumbing.py:155-160` |
| [`UnquotedRoute`](#interface-UnquotedRoute) | class | ×2 | ×2 | Refuses a malformed request without FastAPI's echo of what was sent. | `src/backend/http_plumbing.py:44-59` |
| [`live_stream`](#interface-live_stream) | function | ×2 | ×2 | Serve long-lived SSE events, pinging idle connections so proxies keep them open. | `src/backend/http_plumbing.py:122-124` |
| [`stream_completion`](#interface-stream_completion) | function | ×2 | ×2 | Stream a completion as SSE: text becomes `token` events, the usage dict a `usage` event, a failure an `error` event. | `src/backend/http_plumbing.py:100-108` |
| [`REVALIDATE`](#interface-REVALIDATE) | constant | ×1 | ×2 |  | `src/backend/http_plumbing.py:128` |
| [`TransferMiddleware`](#interface-TransferMiddleware) | class | ×1 | ×1 | Inflate gzip request bodies, validate and compress whole JSON/text responses. | `src/backend/http_plumbing.py:233-294` |
| [`accepted_encoding`](#interface-accepted_encoding) | function | ×1 | ×1 | The first of the *available* encodings the request's `Accept-Encoding` names without refusing it (`q=0`). | `src/backend/http_plumbing.py:199-206` |
| [`decode_image`](#interface-decode_image) | function | ×1 | ×1 | Decode a raw or `data:image/...;base64,` string to bytes. | `src/backend/http_plumbing.py:62-69` |
| [`not_modified`](#interface-not_modified) | function | ×1 | ×2 | A 304 carrying *etag* and *cache_control* when `If-None-Match` lists *etag* (weak comparison), else None. | `src/backend/http_plumbing.py:148-152` |
| [`sse_tool_event_stream`](#interface-sse_tool_event_stream) | function | ×1 | ×1 | Forward a tool-loop event stream. `token` data stays raw text, everything else is JSON. | `src/backend/http_plumbing.py:111-119` |
| [`widen_socket_compression`](#interface-widen_socket_compression) | function | ×1 | ×1 | Let every WebSocket compress against the last 32 KB it sent instead of uvicorn's fixed 4 KB. | `src/backend/http_plumbing.py:309-316` |
| [`Rule`](#interface-Rule) | constant | ×0 | ×0 |  | `src/backend/http_plumbing.py:27` |
| [`etag_matches`](#interface-etag_matches) | function | ×0 | ×0 | Whether an ``If-None-Match`` header lists *etag* (weak comparison). | `src/backend/http_plumbing.py:140-145` |

<a id="interface-http_errors"></a>

**`http_errors`** · `src/backend/http_plumbing.py:33-41` · function · ×28 files · ×149 uses

```python
def http_errors(*rules: Rule) -> Iterator[None]
```

Re-raise as `HTTPException` per the first matching `(exception, status, detail)` rule, a `None` detail uses `str(exc)`.

<a id="interface-content_policy"></a>

**`content_policy`** · `src/backend/http_plumbing.py:155-160` · function · ×3 files · ×5 uses

```python
def content_policy(mime: str) -> dict[str, str]
```

User bytes render on the API origin, so they are sandboxed: HTML or SVG among them cannot run script there.

PDFs stay unsandboxed: browsers refuse to show them in a sandboxed document, and their viewer runs apart from the page.

<a id="interface-UnquotedRoute"></a>

**`UnquotedRoute`** · `src/backend/http_plumbing.py:44-59` · class · ×2 files · ×2 uses

```python
class UnquotedRoute(APIRoute)
```

Refuses a malformed request without FastAPI's echo of what was sent.

For requests that hold a secret, or a value the echo cannot write as JSON, such as NaN.

<a id="interface-live_stream"></a>

**`live_stream`** · `src/backend/http_plumbing.py:122-124` · function · ×2 files · ×2 uses

```python
def live_stream(events: AsyncIterator[dict[str, str]]) -> EventSourceResponse
```

Serve long-lived SSE events, pinging idle connections so proxies keep them open.

<a id="interface-stream_completion"></a>

**`stream_completion`** · `src/backend/http_plumbing.py:100-108` · function · ×2 files · ×2 uses

```python
def stream_completion(model: str, messages: list[dict[str, Any]], **kwargs: Any) -> EventSourceResponse
```

Stream a completion as SSE: text becomes `token` events, the usage dict a `usage` event, a failure an `error` event.

<a id="interface-REVALIDATE"></a>

**`REVALIDATE`** · `src/backend/http_plumbing.py:128` · constant · ×1 files · ×2 uses

```python
REVALIDATE
```

<a id="interface-TransferMiddleware"></a>

**`TransferMiddleware`** · `src/backend/http_plumbing.py:233-294` · class · ×1 files · ×1 uses

```python
class TransferMiddleware
```

Inflate gzip request bodies, validate and compress whole JSON/text responses.

- ``Content-Encoding: gzip`` request bodies (large JSON the frontend sends, e.g. chat saves) reach routes inflated
- GET: the route's weak ETag, else one of the body, plus ``private, no-cache``, a matching ``If-None-Match`` gets 304 without it
- Brotli, else gzip, when the client accepts it and the body has at least ``_COMPRESS_MIN_BYTES``
- Streamed bodies (SSE, proxies, files), ranges and responses with their own strong ETag or encoding pass through

<a id="interface-accepted_encoding"></a>

**`accepted_encoding`** · `src/backend/http_plumbing.py:199-206` · function · ×1 files · ×1 uses

```python
def accepted_encoding(request_headers: Headers, available: Iterable[str]) -> str | None
```

The first of the *available* encodings the request's `Accept-Encoding` names without refusing it (`q=0`).

<a id="interface-decode_image"></a>

**`decode_image`** · `src/backend/http_plumbing.py:62-69` · function · ×1 files · ×1 uses

```python
def decode_image(base64_data: str | None) -> bytes | None
```

Decode a raw or `data:image/...;base64,` string to bytes.

<a id="interface-not_modified"></a>

**`not_modified`** · `src/backend/http_plumbing.py:148-152` · function · ×1 files · ×2 uses

```python
def not_modified(request: Request, etag: str, cache_control: str = REVALIDATE) -> Response | None
```

A 304 carrying *etag* and *cache_control* when `If-None-Match` lists *etag* (weak comparison), else None.

<a id="interface-sse_tool_event_stream"></a>

**`sse_tool_event_stream`** · `src/backend/http_plumbing.py:111-119` · function · ×1 files · ×1 uses

```python
def sse_tool_event_stream(events: AsyncGenerator[tuple[str, Any], None]) -> EventSourceResponse
```

Forward a tool-loop event stream. `token` data stays raw text, everything else is JSON.

<a id="interface-widen_socket_compression"></a>

**`widen_socket_compression`** · `src/backend/http_plumbing.py:309-316` · function · ×1 files · ×1 uses

```python
def widen_socket_compression() -> None
```

Let every WebSocket compress against the last 32 KB it sent instead of uvicorn's fixed 4 KB.

A streamed thread item repeats its whole text in every update, which a 4 KB window misses once the item is longer:
the frames of real sessions shrink by a third. uvicorn has no option for it, hence the replaced name in its module;
`tests/test_http_transfer.py` checks the negotiated window, so an uvicorn that moves it fails there.

<a id="interface-Rule"></a>

**`Rule`** · `src/backend/http_plumbing.py:27` · constant · ×0 files · ×0 uses

```python
Rule
```

<a id="interface-etag_matches"></a>

**`etag_matches`** · `src/backend/http_plumbing.py:140-145` · function · ×0 files · ×0 uses

```python
def etag_matches(if_none_match: str | None, etag: str) -> bool
```

Whether an ``If-None-Match`` header lists *etag* (weak comparison).
