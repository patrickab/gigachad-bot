# `src/backend/http_plumbing.py`

Shared HTTP helpers of the backend: error mapping, event streams, heartbeats, content policy, caching, compression.

Routes use it to turn library errors into HTTP answers, to stream model output to the browser and to keep long-lived streams and sockets alive. Its middleware wraps the whole app, so that JSON and text answers are compressed and revalidated without each route doing it.

Consumes:
- Model output streamed by the completion library
- sse-starlette: the response closes its body generator when the client leaves, and sends the ping built here
- uvicorn's websocket module, in which the socket compression factory is replaced by name

Provides:
- Completion and tool event streams that end with `done`, or with `error` when the turn failed; long-lived change streams send neither
- A client that leaves a completion or tool stream ends the model call and the tool behind it
- A heartbeat every 15 s on long-lived streams (a `ping` event with data `{}`) and, on request, on a WebSocket (`{"type": "ping"}`)
- Error mapping whose detail is the exception's message, a fixed text, or a `code` and `message` pair
- Middleware that inflates gzip request bodies, compresses whole JSON and text answers from 1 KB with brotli, else gzip, as the client accepts, and adds ETag and 304 to those that answer a GET; a route's own weak ETag is kept in place of the body's
- The choice of encoding from `Accept-Encoding`, also used for the static frontend files
- WebSocket compression against the last 32 KB sent instead of uvicorn's fixed 4 KB
- The one sandbox policy for user files served on the API origin, used by the file viewer, share-link and thread routes
- A route class that answers a malformed request with a fixed 422, without FastAPI's echo of the input, for secrets and for values the echo cannot write as JSON

Invariants:
- Streams, byte ranges and answers with their own strong ETag or encoding pass the middleware untouched
- A route's weak ETag must stand for the content in any encoding, since the middleware compresses that body
- An inflated request body is limited to 512 MB, since a few KB of gzip could otherwise expand without limit
- The heartbeat interval and the name `ping` are what pages rely on: one that got a ping drops the connection after three silent intervals (`src/frontend/lib/client/streams/connection.ts`)

Facts:
- The library's own SSE ping is a comment and a browser drops an event without data, so the ping is a named event with data
- The socket heartbeat sends beside the route's own sender and stops once the socket is no longer connected
- PDFs are exempt from the sandbox policy: browsers refuse to show them in a sandboxed document
- The shared 304 answer carries no content policy: a route serving user files adds it itself
- Completion and tool event streams send `X-Accel-Buffering: no` and `no-transform`: some proxies otherwise hold a small reply back until it is complete
- A failure during a completion or tool stream arrives as an `error` event, because the status 200 is already sent
- A cancelled completion or tool stream yields neither `done` nor `error`, so a reader must take the missing `done` as a cut
- Bodies from 256 KB are hashed and compressed in a thread so that running streams do not stall
- Compression uses fast settings (brotli quality 5, gzip level 1): bodies are compressed for each answer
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
- [`src/backend/routes/file_watch.py`](routes/file_watch.py.md)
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
- [`src/backend/routes/vault_access.py`](routes/vault_access.py.md)
- [`src/backend/routes/workbench.py`](routes/workbench.py.md)
- [`src/backend/server.py`](server.py.md)
- [`src/backend/thread_feed.py`](thread_feed.py.md)
- [`src/backend/ui.py`](ui.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`http_errors`](#interface-http_errors) | function | ×29 | ×162 | Turn an exception into the `HTTPException` of the first rule that names it; others pass through. | `src/backend/http_plumbing.py:35-43` |
| [`UnquotedRoute`](#interface-UnquotedRoute) | class | ×5 | ×5 | Refuses a malformed request without FastAPI's echo of what was sent. | `src/backend/http_plumbing.py:46-61` |
| [`heartbeat`](#interface-heartbeat) | function | ×5 | ×5 | Send `{"type": "ping"}` regularly on the accepted *websocket* during the block, also beside other senders. | `src/backend/http_plumbing.py:132-149` |
| [`content_policy`](#interface-content_policy) | function | ×3 | ×5 | Headers that keep a user's file from running script on the API's origin. | `src/backend/http_plumbing.py:179-182` |
| [`live_stream`](#interface-live_stream) | function | ×2 | ×2 | Serve long-lived SSE events with a regular `ping` event, which keeps proxies from closing an idle connection. | `src/backend/http_plumbing.py:121-128` |
| [`stream_completion`](#interface-stream_completion) | function | ×2 | ×2 | Stream a completion: `token` events with raw text, one `usage` event, then `done` or `error`. | `src/backend/http_plumbing.py:99-107` |
| [`REVALIDATE`](#interface-REVALIDATE) | constant | ×1 | ×2 |  | `src/backend/http_plumbing.py:153` |
| [`TransferMiddleware`](#interface-TransferMiddleware) | class | ×1 | ×1 | Inflates gzip request bodies, and answers whole JSON and text bodies compressed and, for GET, with an ETag or a 304. | `src/backend/http_plumbing.py:255-313` |
| [`accepted_encoding`](#interface-accepted_encoding) | function | ×1 | ×1 | The first of the *available* encodings that the request accepts. | `src/backend/http_plumbing.py:221-228` |
| [`decode_image`](#interface-decode_image) | function | ×1 | ×1 | Decode a raw or `data:image/...;base64,` string to bytes. | `src/backend/http_plumbing.py:64-71` |
| [`not_modified`](#interface-not_modified) | function | ×1 | ×2 | A 304 answer when the client already holds *etag*, else None. | `src/backend/http_plumbing.py:172-176` |
| [`sse_tool_event_stream`](#interface-sse_tool_event_stream) | function | ×1 | ×1 | Stream the named events of a tool loop: text stays raw, other data becomes JSON. | `src/backend/http_plumbing.py:110-118` |
| [`widen_socket_compression`](#interface-widen_socket_compression) | function | ×1 | ×1 | Let WebSockets compress against the last 32 KB they sent, since thread updates repeat their whole text. | `src/backend/http_plumbing.py:327-330` |
| [`Rule`](#interface-Rule) | constant | ×0 | ×0 |  | `src/backend/http_plumbing.py:29` |
| [`etag_matches`](#interface-etag_matches) | function | ×0 | ×0 | Whether an `If-None-Match` header lists *etag*, weak and strong tags alike. | `src/backend/http_plumbing.py:164-169` |

<a id="interface-http_errors"></a>

**`http_errors`** · `src/backend/http_plumbing.py:35-43` · function · ×29 files · ×162 uses

```python
def http_errors(*rules: Rule) -> Iterator[None]
```

Turn an exception into the `HTTPException` of the first rule that names it; others pass through.

<a id="interface-UnquotedRoute"></a>

**`UnquotedRoute`** · `src/backend/http_plumbing.py:46-61` · class · ×5 files · ×5 uses

```python
class UnquotedRoute(APIRoute)
```

Refuses a malformed request without FastAPI's echo of what was sent.

For requests that hold a secret, or a value the echo cannot write as JSON, such as NaN.

<a id="interface-heartbeat"></a>

**`heartbeat`** · `src/backend/http_plumbing.py:132-149` · function · ×5 files · ×5 uses

```python
async def heartbeat(websocket: WebSocket) -> AsyncIterator[None]
```

Send `{"type": "ping"}` regularly on the accepted *websocket* during the block, also beside other senders.

<a id="interface-content_policy"></a>

**`content_policy`** · `src/backend/http_plumbing.py:179-182` · function · ×3 files · ×5 uses

```python
def content_policy(mime: str) -> dict[str, str]
```

Headers that keep a user's file from running script on the API's origin.

<a id="interface-live_stream"></a>

**`live_stream`** · `src/backend/http_plumbing.py:121-128` · function · ×2 files · ×2 uses

```python
def live_stream(events: AsyncIterator[dict[str, str]]) -> EventSourceResponse
```

Serve long-lived SSE events with a regular `ping` event, which keeps proxies from closing an idle connection.

<a id="interface-stream_completion"></a>

**`stream_completion`** · `src/backend/http_plumbing.py:99-107` · function · ×2 files · ×2 uses

```python
def stream_completion(model: str, messages: list[dict[str, Any]], **kwargs: Any) -> EventSourceResponse
```

Stream a completion: `token` events with raw text, one `usage` event, then `done` or `error`.

<a id="interface-REVALIDATE"></a>

**`REVALIDATE`** · `src/backend/http_plumbing.py:153` · constant · ×1 files · ×2 uses

```python
REVALIDATE
```

<a id="interface-TransferMiddleware"></a>

**`TransferMiddleware`** · `src/backend/http_plumbing.py:255-313` · class · ×1 files · ×1 uses

```python
class TransferMiddleware
```

Inflates gzip request bodies, and answers whole JSON and text bodies compressed and, for GET, with an ETag or a 304.

Streams, ranges and answers with a strong ETag or an encoding of their own pass unchanged.

<a id="interface-accepted_encoding"></a>

**`accepted_encoding`** · `src/backend/http_plumbing.py:221-228` · function · ×1 files · ×1 uses

```python
def accepted_encoding(request_headers: Headers, available: Iterable[str]) -> str | None
```

The first of the *available* encodings that the request accepts.

<a id="interface-decode_image"></a>

**`decode_image`** · `src/backend/http_plumbing.py:64-71` · function · ×1 files · ×1 uses

```python
def decode_image(base64_data: str | None) -> bytes | None
```

Decode a raw or `data:image/...;base64,` string to bytes.

<a id="interface-not_modified"></a>

**`not_modified`** · `src/backend/http_plumbing.py:172-176` · function · ×1 files · ×2 uses

```python
def not_modified(request: Request, etag: str, cache_control: str = REVALIDATE) -> Response | None
```

A 304 answer when the client already holds *etag*, else None.

<a id="interface-sse_tool_event_stream"></a>

**`sse_tool_event_stream`** · `src/backend/http_plumbing.py:110-118` · function · ×1 files · ×1 uses

```python
def sse_tool_event_stream(events: AsyncGenerator[tuple[str, Any], None]) -> EventSourceResponse
```

Stream the named events of a tool loop: text stays raw, other data becomes JSON.

<a id="interface-widen_socket_compression"></a>

**`widen_socket_compression`** · `src/backend/http_plumbing.py:327-330` · function · ×1 files · ×1 uses

```python
def widen_socket_compression() -> None
```

Let WebSockets compress against the last 32 KB they sent, since thread updates repeat their whole text.

<a id="interface-Rule"></a>

**`Rule`** · `src/backend/http_plumbing.py:29` · constant · ×0 files · ×0 uses

```python
Rule
```

<a id="interface-etag_matches"></a>

**`etag_matches`** · `src/backend/http_plumbing.py:164-169` · function · ×0 files · ×0 uses

```python
def etag_matches(if_none_match: str | None, etag: str) -> bool
```

Whether an `If-None-Match` header lists *etag*, weak and strong tags alike.
