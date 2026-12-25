# `src/frontend/lib/client/http`

The frontend's HTTP access to the backend: typed requests, file downloads, streamed replies and the device id.

Every backend request of the data layer passes through here, except the live connections of the neighbouring `streams` directory, so a backend restart or a stale connection does not surface as a failure in each feature. A call gets the id of this installation attached, which lets the feed of changes tell its own writes from those of other devices. If the backend is unreachable, requests that are safe to repeat wait up to 30 seconds for it; any refused request ends in one uniform error with its status, and with a code and detail where the backend's answer names them.

Chat replies and text recognition come back as event streams from a POST request, which the browser's own EventSource cannot send. `request.ts` starts the stream, `sse.ts` splits it into events, and for chat `streaming.ts` decodes each event and folds tool calls into the message being shown, while the chat turn that reads the stream appends the text and the text of an error. A broken stream is not resumed: reading it throws, and the tool calls the turn left open have to be settled as errors.

## Boundaries

- Only the frontend's data layer (`src/frontend/lib/client/` and its `api`, `state` and `streams` directories) imports from here
- Long-lived live connections with reconnect belong in `src/frontend/lib/client/streams/`; streams here last for one request

## Where to change

- Change which failed requests are retried, for how long, or what an error carries: `src/frontend/lib/client/http/request.ts`
- Handle a new kind of event in the chat reply: `src/frontend/lib/client/http/streaming.ts`

## Parent

- [`src/frontend/lib/client/`](../client.md)

## Contents

| Name                                   | Description |
| -------------------------------------- | --- |
| [`bytes.ts`](http/bytes.ts.md)         | Downloads the raw bytes behind a URL the backend handed out, such as a PDF, image or attachment. |
| [`deviceId.ts`](http/deviceId.ts.md)   | Creates and keeps the id that identifies this installation to the backend. |
| [`request.ts`](http/request.ts.md)     | The data layer's one HTTP client to the backend, with typed calls, retries while it restarts and uniform errors. |
| [`sse.ts`](http/sse.ts.md)             | Reads a server-sent event stream from a POST request, for chat replies and text recognition. |
| [`streaming.ts`](http/streaming.ts.md) | Decodes the chat reply stream and folds its text and tool calls into the assistant message being shown. |

## Imports from

- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/domain/`](../domain.md)

## Imported by

- [`src/frontend/lib/client/`](../client.md)
- [`src/frontend/lib/client/api/`](api.md)
- [`src/frontend/lib/client/state/`](state.md)
- [`src/frontend/lib/client/streams/`](streams.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ApiError`](http/request.ts.md#interface-ApiError) | class | ×20 | ×26 | Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and `detail`… | `src/frontend/lib/client/http/request.ts:20-25` |
| [`apiClient`](http/request.ts.md#interface-apiClient) | constant | ×20 | ×162 | The layer's one HTTP client, typed by the backend's schema; read results through `dataOf`. | `src/frontend/lib/client/http/request.ts:146` |
| [`dataOf`](http/request.ts.md#interface-dataOf) | function | ×20 | ×160 | The body of a 2xx answer; any other status rejects with ApiError. | `src/frontend/lib/client/http/request.ts:158-160` |
| [`fetchBytes`](http/bytes.ts.md#interface-fetchBytes) | function | ×6 | ×6 | The bytes behind `url`; rejects with `ApiError` on a non-2xx. | `src/frontend/lib/client/http/bytes.ts:13-15` |
| [`fileForm`](http/request.ts.md#interface-fileForm) | function | ×6 | ×6 |  | `src/frontend/lib/client/http/request.ts:207-212` |
| [`currentConnectionPool`](http/request.ts.md#interface-currentConnectionPool) | function | ×3 | ×2 |  | `src/frontend/lib/client/http/request.ts:55-57` |
| [`leaveConnectionPool`](http/request.ts.md#interface-leaveConnectionPool) | function | ×3 | ×2 | Send later requests over a fresh connection, once per stuck pool however many callers report it. | `src/frontend/lib/client/http/request.ts:60-62` |
| [`SSEStreamResult`](http/sse.ts.md#interface-SSEStreamResult) | interface | ×2 | ×2 |  | `src/frontend/lib/client/http/sse.ts:7-10` |
| [`getDeviceId`](http/deviceId.ts.md#interface-getDeviceId) | function | ×2 | ×2 | Per-install id sent as X-Device-Id so the sync feed skips this device's own writes. Undefined when storage keeps… | `src/frontend/lib/client/http/deviceId.ts:7-13` |
| [`post`](http/request.ts.md#interface-post) | function | ×2 | ×2 | `retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request. | `src/frontend/lib/client/http/request.ts:203-205` |
| [`requestVoid`](http/request.ts.md#interface-requestVoid) | function | ×2 | ×4 | Like `request` for endpoints whose response body is not read. | `src/frontend/lib/client/http/request.ts:183-185` |
| [`sseStream`](http/request.ts.md#interface-sseStream) | function | ×2 | ×2 | POSTs `body` as JSON and streams the SSE response; a non-2xx rejects with ApiError. | `src/frontend/lib/client/http/request.ts:193-200` |
| [`applyChatStreamEvent`](http/streaming.ts.md#interface-applyChatStreamEvent) | function | ×1 | ×1 | Mutates `msg` in place; the chat store publishes the copy. | `src/frontend/lib/client/http/streaming.ts:70-85` |
| [`decodeChatStreamEvent`](http/streaming.ts.md#interface-decodeChatStreamEvent) | function | ×1 | ×1 | Malformed JSON throws: the stream loop's catch treats it as a failed turn, not a skipped event. | `src/frontend/lib/client/http/streaming.ts:17-36` |
| [`deviceHeaders`](http/deviceId.ts.md#interface-deviceHeaders) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/deviceId.ts:15-18` |
| [`jsonInit`](http/request.ts.md#interface-jsonInit) | function | ×1 | ×2 | `body` as a JSON request; the transport gzips it when large. | `src/frontend/lib/client/http/request.ts:188-190` |
| [`request`](http/request.ts.md#interface-request) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/request.ts:178-180` |
| [`settleRunningToolCalls`](http/streaming.ts.md#interface-settleRunningToolCalls) | function | ×1 | ×1 | Terminal sweep for tool records the turn never resolved (abort, transport failure, SSE error or stream end). Marked… | `src/frontend/lib/client/http/streaming.ts:90-108` |

**`ApiError`** · `src/frontend/lib/client/http/request.ts:20-25` · class · ×20 files · ×26 uses

```ts
export class ApiError extends Error
```

Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
`detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).

**`apiClient`** · `src/frontend/lib/client/http/request.ts:146` · constant · ×20 files · ×162 uses

```ts
export const apiClient
```

The layer's one HTTP client, typed by the backend's schema; read results through `dataOf`.

**`dataOf`** · `src/frontend/lib/client/http/request.ts:158-160` · function · ×20 files · ×160 uses

```ts
export async function dataOf<T>(call: Promise<ApiResult<T>>): Promise<T>
```

The body of a 2xx answer; any other status rejects with ApiError.

**`fetchBytes`** · `src/frontend/lib/client/http/bytes.ts:13-15` · function · ×6 files · ×6 uses

```ts
export async function fetchBytes(url: string, init: ApiInit = {}): Promise<Blob>
```

The bytes behind `url`; rejects with `ApiError` on a non-2xx.

`url` is absolute as given (asset and media URLs, also `blob:` and `data:`), never prefixed with the API base; a
root-relative backend path (`/api/assets/...`) resolves against the backend's root.

**`fileForm`** · `src/frontend/lib/client/http/request.ts:207-212` · function · ×6 files · ×6 uses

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

**`SSEStreamResult`** · `src/frontend/lib/client/http/sse.ts:7-10` · interface · ×2 files · ×2 uses

```ts
export interface SSEStreamResult
```

**`getDeviceId`** · `src/frontend/lib/client/http/deviceId.ts:7-13` · function · ×2 files · ×2 uses

```ts
export function getDeviceId(): string | undefined
```

Per-install id sent as X-Device-Id so the sync feed skips this device's own writes. Undefined when storage keeps nothing (server render, blocked storage).

**`post`** · `src/frontend/lib/client/http/request.ts:203-205` · function · ×2 files · ×2 uses

```ts
export async function post<T>(path: string, body: unknown, options: { retryOffline?: boolean } = {}): Promise<T>
```

`retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request.

**`requestVoid`** · `src/frontend/lib/client/http/request.ts:183-185` · function · ×2 files · ×4 uses

```ts
export async function requestVoid(path: string, init: ApiInit = {}): Promise<void>
```

Like `request` for endpoints whose response body is not read.

**`sseStream`** · `src/frontend/lib/client/http/request.ts:193-200` · function · ×2 files · ×2 uses

```ts
export function sseStream(path: string, body: Record<string, unknown>): SSEStreamResult
```

POSTs `body` as JSON and streams the SSE response; a non-2xx rejects with ApiError.

**`applyChatStreamEvent`** · `src/frontend/lib/client/http/streaming.ts:70-85` · function · ×1 files · ×1 uses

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

**`jsonInit`** · `src/frontend/lib/client/http/request.ts:188-190` · function · ×1 files · ×2 uses

```ts
export async function jsonInit(method: string, body: unknown): Promise<RequestInit>
```

`body` as a JSON request; the transport gzips it when large.

**`request`** · `src/frontend/lib/client/http/request.ts:178-180` · function · ×1 files · ×1 uses

```ts
export async function request<T>(path: string, options: ApiInit = {}): Promise<T>
```

**`settleRunningToolCalls`** · `src/frontend/lib/client/http/streaming.ts:90-108` · function · ×1 files · ×1 uses

```ts
export function settleRunningToolCalls(msg: Message, reason: string): void
```

Terminal sweep for tool records the turn never resolved (abort, transport failure,
 SSE error or stream end). Marked `error` rather than a new status so a saved chat
 reloads a stated failure instead of a spinner. Mutates `msg` in place.
