# `src/frontend/lib/backend/sse.ts`

?

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imported by

- [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md)
- [`src/frontend/lib/backend/api/http.ts`](api/http.ts.md)
- [`src/frontend/lib/backend/api/system.ts`](api/system.ts.md)
- [`src/frontend/lib/backend/streaming.ts`](streaming.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SSEStreamResult`](#interface-SSEStreamResult) | interface | ×3 | ×3 |  | `src/frontend/lib/backend/sse.ts:6-9` |
| [`SSEEvent`](#interface-SSEEvent) | interface | ×1 | ×1 |  | `src/frontend/lib/backend/sse.ts:1-4` |
| [`createSSEStream`](#interface-createSSEStream) | function | ×1 | ×1 | POST-based SSE (EventSource cannot POST): `open` sends the request. Aborting cancels it. Iteration throws on non-2xx. | `src/frontend/lib/backend/sse.ts:35-79` |

<a id="interface-SSEStreamResult"></a>

**`SSEStreamResult`** · `src/frontend/lib/backend/sse.ts:6-9` · interface · ×3 files · ×3 uses

```ts
export interface SSEStreamResult
```

<a id="interface-SSEEvent"></a>

**`SSEEvent`** · `src/frontend/lib/backend/sse.ts:1-4` · interface · ×1 files · ×1 uses

```ts
export interface SSEEvent
```

<a id="interface-createSSEStream"></a>

**`createSSEStream`** · `src/frontend/lib/backend/sse.ts:35-79` · function · ×1 files · ×1 uses

```ts
export function createSSEStream(open: (signal: AbortSignal) => Promise<Response>): SSEStreamResult
```

POST-based SSE (EventSource cannot POST): `open` sends the request. Aborting cancels it. Iteration throws on non-2xx.
