# `src/frontend/lib/client/http`

?

## Parent

- [`src/frontend/lib/client/`](../client.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`bytes.ts`](http/bytes.ts.md)         | Byte reads of URLs the backend handed out (raw files, PDFs, images, attachments, canvas export images). |
| [`deviceId.ts`](http/deviceId.ts.md)   | The per-install device id, kept in the platform's storage and sent as `X-Device-Id` on every request. |
| [`request.ts`](http/request.ts.md)     | The layer's one HTTP client: `openapi-fetch` typed by the backend's schema (`generated/openapi.ts`), plus the transport… |
| [`sse.ts`](http/sse.ts.md)             | Reads a `text/event-stream` response body into events, for the POST streams `EventSource` cannot open (chat, OCR). |
| [`streaming.ts`](http/streaming.ts.md) | Decodes the chat stream's SSE events and folds them into the streamed assistant message. |

## Imports from

- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/generated/`](generated.md)
- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/api/`](api.md)
- [`src/frontend/lib/client/state/`](state.md)
- [`src/frontend/lib/client/streams/`](streams.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`apiClient`](http/request.ts.md#interface-apiClient) | constant | ×19 | ×150 | The layer's one HTTP client, typed by the backend's schema; read results through `dataOf`. | `src/frontend/lib/client/http/request.ts:146` |
| [`dataOf`](http/request.ts.md#interface-dataOf) | function | ×19 | ×148 | The body of a 2xx answer; any other status rejects with ApiError. | `src/frontend/lib/client/http/request.ts:158-160` |
| [`ApiError`](http/request.ts.md#interface-ApiError) | class | ×17 | ×17 | Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and `detail`… | `src/frontend/lib/client/http/request.ts:20-25` |
| [`fetchBytes`](http/bytes.ts.md#interface-fetchBytes) | function | ×6 | ×6 | The bytes behind `url`; rejects with `ApiError` on a non-2xx. | `src/frontend/lib/client/http/bytes.ts:13-15` |
| [`fileForm`](http/request.ts.md#interface-fileForm) | function | ×6 | ×7 |  | `src/frontend/lib/client/http/request.ts:220-225` |
| [`currentConnectionPool`](http/request.ts.md#interface-currentConnectionPool) | function | ×3 | ×2 |  | `src/frontend/lib/client/http/request.ts:55-57` |
| [`leaveConnectionPool`](http/request.ts.md#interface-leaveConnectionPool) | function | ×3 | ×2 | Send later requests over a fresh connection, once per stuck pool however many callers report it. | `src/frontend/lib/client/http/request.ts:60-62` |
| [`requestVoid`](http/request.ts.md#interface-requestVoid) | function | ×3 | ×6 | Like `request` for endpoints whose response body is not read. | `src/frontend/lib/client/http/request.ts:183-185` |
| [`SSEStreamResult`](http/sse.ts.md#interface-SSEStreamResult) | interface | ×2 | ×2 |  | `src/frontend/lib/client/http/sse.ts:7-10` |
| [`getDeviceId`](http/deviceId.ts.md#interface-getDeviceId) | function | ×2 | ×2 | Per-install id sent as X-Device-Id so the sync feed skips this device's own writes. Undefined when storage keeps… | `src/frontend/lib/client/http/deviceId.ts:7-13` |
| [`jsonInit`](http/request.ts.md#interface-jsonInit) | function | ×2 | ×3 | `body` as a JSON request; the transport gzips it when large. | `src/frontend/lib/client/http/request.ts:188-190` |
| [`post`](http/request.ts.md#interface-post) | function | ×2 | ×2 | `retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request. | `src/frontend/lib/client/http/request.ts:203-205` |
| [`sseStream`](http/request.ts.md#interface-sseStream) | function | ×2 | ×2 | POSTs `body` as JSON and streams the SSE response; a non-2xx rejects with ApiError. | `src/frontend/lib/client/http/request.ts:193-200` |
| [`applyChatStreamEvent`](http/streaming.ts.md#interface-applyChatStreamEvent) | function | ×1 | ×2 | Mutates `msg` in place; the chat store publishes the copy. | `src/frontend/lib/client/http/streaming.ts:70-88` |
| [`decodeChatStreamEvent`](http/streaming.ts.md#interface-decodeChatStreamEvent) | function | ×1 | ×1 | Malformed JSON throws: the stream loop's catch treats it as a failed turn, not a skipped event. | `src/frontend/lib/client/http/streaming.ts:17-36` |
| [`deviceHeaders`](http/deviceId.ts.md#interface-deviceHeaders) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/deviceId.ts:15-18` |
| [`request`](http/request.ts.md#interface-request) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/request.ts:178-180` |
| [`settleRunningToolCalls`](http/streaming.ts.md#interface-settleRunningToolCalls) | function | ×1 | ×1 | Terminal sweep for tool records the turn never resolved (abort, transport failure, SSE error or stream end). Marked… | `src/frontend/lib/client/http/streaming.ts:93-111` |

**`apiClient`** · `src/frontend/lib/client/http/request.ts:146` · constant · ×19 files · ×150 uses

```ts
export const apiClient
```

The layer's one HTTP client, typed by the backend's schema; read results through `dataOf`.

**`dataOf`** · `src/frontend/lib/client/http/request.ts:158-160` · function · ×19 files · ×148 uses

```ts
export async function dataOf<T>(call: Promise<ApiResult<T>>): Promise<T>
```

The body of a 2xx answer; any other status rejects with ApiError.

**`ApiError`** · `src/frontend/lib/client/http/request.ts:20-25` · class · ×17 files · ×17 uses

```ts
export class ApiError extends Error
```

Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
`detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).

**`fetchBytes`** · `src/frontend/lib/client/http/bytes.ts:13-15` · function · ×6 files · ×6 uses

```ts
export async function fetchBytes(url: string, init: ApiInit = {}): Promise<Blob>
```

The bytes behind `url`; rejects with `ApiError` on a non-2xx.

`url` is absolute as given (asset and media URLs, also `blob:` and `data:`), never prefixed with the API base; a
root-relative backend path (`/api/assets/...`) resolves against the backend's root.

**`fileForm`** · `src/frontend/lib/client/http/request.ts:220-225` · function · ×6 files · ×7 uses

```ts
export function fileForm(file: File | Blob, filename?: string): FormData
```

**`currentConnectionPool`** · `src/frontend/lib/client/http/request.ts:55-57` · function · ×3 files · ×2 uses

```ts
export function currentConnectionPool(): number
```

**`leaveConnectionPool`** · `src/frontend/lib/client/http/request.ts:60-62` · function · ×3 files · ×2 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection, once per stuck pool however many callers report it.

**`requestVoid`** · `src/frontend/lib/client/http/request.ts:183-185` · function · ×3 files · ×6 uses

```ts
export async function requestVoid(path: string, init: ApiInit = {}): Promise<void>
```

Like `request` for endpoints whose response body is not read.

**`SSEStreamResult`** · `src/frontend/lib/client/http/sse.ts:7-10` · interface · ×2 files · ×2 uses

```ts
export interface SSEStreamResult
```

**`getDeviceId`** · `src/frontend/lib/client/http/deviceId.ts:7-13` · function · ×2 files · ×2 uses

```ts
export function getDeviceId(): string | undefined
```

Per-install id sent as X-Device-Id so the sync feed skips this device's own writes. Undefined when storage keeps nothing (server render, blocked storage).

**`jsonInit`** · `src/frontend/lib/client/http/request.ts:188-190` · function · ×2 files · ×3 uses

```ts
export async function jsonInit(method: string, body: unknown, headers: Record<string, string> = {}): Promise<RequestInit>
```

`body` as a JSON request; the transport gzips it when large.

**`post`** · `src/frontend/lib/client/http/request.ts:203-205` · function · ×2 files · ×2 uses

```ts
export async function post<T>(path: string, body: unknown, options: { retryOffline?: boolean } = {}): Promise<T>
```

`retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request.

**`sseStream`** · `src/frontend/lib/client/http/request.ts:193-200` · function · ×2 files · ×2 uses

```ts
export function sseStream(path: string, body: Record<string, unknown>): SSEStreamResult
```

POSTs `body` as JSON and streams the SSE response; a non-2xx rejects with ApiError.

**`applyChatStreamEvent`** · `src/frontend/lib/client/http/streaming.ts:70-88` · function · ×1 files · ×2 uses

```ts
export function applyChatStreamEvent(msg: Message, event: MessageStreamEvent): void
```

Mutates `msg` in place; the chat store publishes the copy.

**`decodeChatStreamEvent`** · `src/frontend/lib/client/http/streaming.ts:17-36` · function · ×1 files · ×1 uses

```ts
export function decodeChatStreamEvent(event: SSEEvent): ChatStreamEvent | null
```

Malformed JSON throws: the stream loop's catch treats it as a failed turn, not a skipped event.

**`deviceHeaders`** · `src/frontend/lib/client/http/deviceId.ts:15-18` · function · ×1 files · ×1 uses

```ts
export function deviceHeaders(): Record<string, string>
```

**`request`** · `src/frontend/lib/client/http/request.ts:178-180` · function · ×1 files · ×1 uses

```ts
export async function request<T>(path: string, options: ApiInit = {}): Promise<T>
```

**`settleRunningToolCalls`** · `src/frontend/lib/client/http/streaming.ts:93-111` · function · ×1 files · ×1 uses

```ts
export function settleRunningToolCalls(msg: Message, reason: string): void
```

Terminal sweep for tool records the turn never resolved (abort, transport failure,
 SSE error or stream end). Marked `error` rather than a new status so a saved chat
 reloads a stated failure instead of a spinner. Mutates `msg` in place.
