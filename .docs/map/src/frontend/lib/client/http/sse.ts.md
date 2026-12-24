# `src/frontend/lib/client/http/sse.ts`

Reads a server-sent event stream from a POST request, for chat replies and text recognition.

The browser's own EventSource can only GET, while these streams need a request body.

Consumes:
- A function that sends the request and answers the response

Provides:
- An abortable stream iterated event by event

Facts:
- The request starts when the stream is created, not when it is first iterated
- It never reconnects or resumes: a broken connection makes the iteration throw
- Lines can be split over chunks, and an event left without its closing blank line is still delivered at the end
- Event ids and retry fields are ignored

## Directory

- [`src/frontend/lib/client/http/`](../http.md)

## Imported by

- [`src/frontend/lib/client/api/chat.ts`](../api/chat.ts.md)
- [`src/frontend/lib/client/api/system.ts`](../api/system.ts.md)
- [`src/frontend/lib/client/http/request.ts`](request.ts.md)
- [`src/frontend/lib/client/http/streaming.ts`](streaming.ts.md)
- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SSEStreamResult`](#interface-SSEStreamResult) | interface | ×3 | ×3 |  | `src/frontend/lib/client/http/sse.ts:7-10` |
| [`SSEEvent`](#interface-SSEEvent) | interface | ×1 | ×1 | Reads a `text/event-stream` response body into events, for the POST streams `EventSource` cannot open (chat, OCR). | `src/frontend/lib/client/http/sse.ts:2-5` |
| [`createSSEStream`](#interface-createSSEStream) | function | ×1 | ×1 | POST-based SSE (EventSource cannot POST): `open` sends the request. Aborting cancels it. Iteration throws on non-2xx. | `src/frontend/lib/client/http/sse.ts:36-80` |

<a id="interface-SSEStreamResult"></a>

**`SSEStreamResult`** · `src/frontend/lib/client/http/sse.ts:7-10` · interface · ×3 files · ×3 uses

```ts
export interface SSEStreamResult
```

<a id="interface-SSEEvent"></a>

**`SSEEvent`** · `src/frontend/lib/client/http/sse.ts:2-5` · interface · ×1 files · ×1 uses

```ts
export interface SSEEvent
```

Reads a `text/event-stream` response body into events, for the POST streams `EventSource` cannot open (chat, OCR).

<a id="interface-createSSEStream"></a>

**`createSSEStream`** · `src/frontend/lib/client/http/sse.ts:36-80` · function · ×1 files · ×1 uses

```ts
export function createSSEStream(open: (signal: AbortSignal) => Promise<Response>): SSEStreamResult
```

POST-based SSE (EventSource cannot POST): `open` sends the request. Aborting cancels it. Iteration throws on non-2xx.
