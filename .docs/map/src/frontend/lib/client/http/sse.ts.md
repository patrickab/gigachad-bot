# `src/frontend/lib/client/http/sse.ts`

Reads a server-sent event stream from a POST request, for chat replies and text recognition.

The browser's own EventSource can only GET, while these streams need a request body.

Consumes:
- A function that sends the request and answers the response

Provides:
- An abortable stream iterated event by event
- A report of every event to the platform, for the performance records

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
| [`SSEStreamResult`](#interface-SSEStreamResult) | interface | ×3 | ×3 |  | `src/frontend/lib/client/http/sse.ts:10-13` |
| [`SSEEvent`](#interface-SSEEvent) | interface | ×1 | ×1 |  | `src/frontend/lib/client/http/sse.ts:5-8` |
| [`createSSEStream`](#interface-createSSEStream) | function | ×1 | ×1 | POST-based SSE (EventSource cannot POST): `open` sends the request. Aborting cancels it. Iteration throws on non-2xx. | `src/frontend/lib/client/http/sse.ts:39-86` |

<a id="interface-SSEStreamResult"></a>

**`SSEStreamResult`** · `src/frontend/lib/client/http/sse.ts:10-13` · interface · ×3 files · ×3 uses

```ts
export interface SSEStreamResult
```

<a id="interface-SSEEvent"></a>

**`SSEEvent`** · `src/frontend/lib/client/http/sse.ts:5-8` · interface · ×1 files · ×1 uses

```ts
export interface SSEEvent
```

<a id="interface-createSSEStream"></a>

**`createSSEStream`** · `src/frontend/lib/client/http/sse.ts:39-86` · function · ×1 files · ×1 uses

```ts
export function createSSEStream(open: (signal: AbortSignal) => Promise<Response>): SSEStreamResult
```

POST-based SSE (EventSource cannot POST): `open` sends the request. Aborting cancels it. Iteration throws on non-2xx.
