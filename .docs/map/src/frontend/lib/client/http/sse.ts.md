# `src/frontend/lib/client/http/sse.ts`

Reads a server-sent event stream from a POST request, for chat replies and text recognition.

The browser's own EventSource can only GET, while these streams need a request body.

Consumes:
- A function that sends the request, answers the response and rejects a non-2xx one itself: the status is not checked here

Provides:
- An abortable stream iterated event by event
- A report of every event to the platform, for the performance records
- `UnansweredRequestError` when no answer came: the transport's retries are used up, so a caller must not repeat the request; a plain `TypeError` means the stream broke after it was answered

Facts:
- The request starts when the stream is created, not when it is first iterated
- It never reconnects or resumes: a broken connection makes the iteration throw
- Lines can be split over chunks, and an event left without its closing blank line is still delivered at the end
- Event ids and retry fields are ignored

## Directory

- [`src/frontend/lib/client/http/`](../http.md)

## Imports

- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)

## Imported by

- [`src/frontend/lib/client/api/chat.ts`](../api/chat.ts.md)
- [`src/frontend/lib/client/api/system.ts`](../api/system.ts.md)
- [`src/frontend/lib/client/http/request.ts`](request.ts.md)
- [`src/frontend/lib/client/http/streaming.ts`](streaming.ts.md)
- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SSEStreamResult`](#interface-SSEStreamResult) | interface | ×3 | ×3 |  | `src/frontend/lib/client/http/sse.ts:9-12` |
| [`SSEEvent`](#interface-SSEEvent) | interface | ×1 | ×1 |  | `src/frontend/lib/client/http/sse.ts:4-7` |
| [`UnansweredRequestError`](#interface-UnansweredRequestError) | class | ×1 | ×1 | No answer came to the request that opens a stream: a stream that breaks once answered throws a plain `TypeError`. | `src/frontend/lib/client/http/sse.ts:15` |
| [`createSSEStream`](#interface-createSSEStream) | function | ×1 | ×1 | Streams the events of the response `open` requests at once. Iteration throws when `open` rejects and on a broken… | `src/frontend/lib/client/http/sse.ts:46-89` |

<a id="interface-SSEStreamResult"></a>

**`SSEStreamResult`** · `src/frontend/lib/client/http/sse.ts:9-12` · interface · ×3 files · ×3 uses

```ts
export interface SSEStreamResult
```

<a id="interface-SSEEvent"></a>

**`SSEEvent`** · `src/frontend/lib/client/http/sse.ts:4-7` · interface · ×1 files · ×1 uses

```ts
export interface SSEEvent
```

<a id="interface-UnansweredRequestError"></a>

**`UnansweredRequestError`** · `src/frontend/lib/client/http/sse.ts:15` · class · ×1 files · ×1 uses

```ts
export class UnansweredRequestError extends TypeError
```

No answer came to the request that opens a stream: a stream that breaks once answered throws a plain `TypeError`.

<a id="interface-createSSEStream"></a>

**`createSSEStream`** · `src/frontend/lib/client/http/sse.ts:46-89` · function · ×1 files · ×1 uses

```ts
export function createSSEStream(open: (signal: AbortSignal) => Promise<Response>): SSEStreamResult
```

Streams the events of the response `open` requests at once. Iteration throws when `open` rejects and on a broken connection.
