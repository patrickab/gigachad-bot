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
| [`streaming.ts`](http/streaming.ts.md) | Decodes the chat reply stream and keeps the tool calls of the assistant message in step with it. |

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
| [`ApiError`](http/request.ts.md#interface-ApiError) | class | ×27 | ×37 | A non-2xx answer: its status, and the `code` and `detail` where the backend's refusal names them. | `src/frontend/lib/client/http/request.ts:13-18` |
| [`apiClient`](http/request.ts.md#interface-apiClient) | constant | ×27 | ×238 | The HTTP client typed by the backend's schema; read results through `dataOf`. | `src/frontend/lib/client/http/request.ts:138` |
| [`dataOf`](http/request.ts.md#interface-dataOf) | function | ×24 | ×219 | The body of a 2xx answer; any other status rejects with ApiError. | `src/frontend/lib/client/http/request.ts:149-151` |
| [`fetchBytes`](http/bytes.ts.md#interface-fetchBytes) | function | ×6 | ×6 | The bytes behind `url`, absolute (also `blob:` and `data:`) or a backend path from `/api` on. Rejects with `ApiError`… | `src/frontend/lib/client/http/bytes.ts:6-8` |
| [`fileForm`](http/request.ts.md#interface-fileForm) | function | ×6 | ×6 | The multipart body of an upload, the file under `file`. | `src/frontend/lib/client/http/request.ts:205-211` |
| [`currentConnectionPool`](http/request.ts.md#interface-currentConnectionPool) | function | ×4 | ×3 |  | `src/frontend/lib/client/http/request.ts:45-47` |
| [`leaveConnectionPool`](http/request.ts.md#interface-leaveConnectionPool) | function | ×4 | ×3 | Send later requests over a fresh connection. Does nothing when `pool` was left already. | `src/frontend/lib/client/http/request.ts:50-52` |
| [`relayedDataOf`](http/request.ts.md#interface-relayedDataOf) | function | ×3 | ×19 | `dataOf` for a relay to genai-host: a refusal rejects with ApiError carrying genai-host's message and code. | `src/frontend/lib/client/http/request.ts:159-165` |
| [`SSEStreamResult`](http/sse.ts.md#interface-SSEStreamResult) | interface | ×2 | ×2 |  | `src/frontend/lib/client/http/sse.ts:9-12` |
| [`getDeviceId`](http/deviceId.ts.md#interface-getDeviceId) | function | ×2 | ×2 | Undefined when storage keeps nothing (server render, blocked storage). | `src/frontend/lib/client/http/deviceId.ts:7-13` |
| [`post`](http/request.ts.md#interface-post) | function | ×2 | ×2 |  | `src/frontend/lib/client/http/request.ts:200-202` |
| [`sseStream`](http/request.ts.md#interface-sseStream) | function | ×2 | ×2 | POSTs `body` as JSON and streams the events of the answer. Reading them throws `ApiError` on a non-2xx. | `src/frontend/lib/client/http/request.ts:191-198` |
| [`ApiInit`](http/request.ts.md#interface-ApiInit) | type | ×1 | ×1 | - `retryOffline` sends also a POST again while the backend is unreachable: only for one that is safe to repeat | `src/frontend/lib/client/http/request.ts:65` |
| [`UnansweredRequestError`](http/sse.ts.md#interface-UnansweredRequestError) | class | ×1 | ×1 | No answer came to the request that opens a stream: a stream that breaks once answered throws a plain `TypeError`. | `src/frontend/lib/client/http/sse.ts:15` |
| [`applyToolCallEvent`](http/streaming.ts.md#interface-applyToolCallEvent) | function | ×1 | ×1 | Changes the tool calls of `msg` in place; progress or a result of a call it does not hold is dropped. | `src/frontend/lib/client/http/streaming.ts:40-59` |
| [`decodeChatStreamEvent`](http/streaming.ts.md#interface-decodeChatStreamEvent) | function | ×1 | ×1 | Null for an event name this app does not know, as a newer backend may send. Throws on malformed JSON. | `src/frontend/lib/client/http/streaming.ts:18-37` |
| [`deviceHeaders`](http/deviceId.ts.md#interface-deviceHeaders) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/deviceId.ts:15-18` |
| [`request`](http/request.ts.md#interface-request) | function | ×1 | ×1 | The JSON answer of the backend route at `path`, which starts below `/api`. | `src/frontend/lib/client/http/request.ts:182-184` |
| [`sendUntyped`](http/request.ts.md#interface-sendUntyped) | function | ×1 | ×1 | Sends `init` as given (its body already serialized) to `url`: an absolute URL, or a root-relative backend path. | `src/frontend/lib/client/http/request.ts:172-177` |
| [`settleRunningToolCalls`](http/streaming.ts.md#interface-settleRunningToolCalls) | function | ×1 | ×1 | Ends the tool calls of `msg` that still run as failed with `reason`, in place. | `src/frontend/lib/client/http/streaming.ts:62-80` |

**`ApiError`** · `src/frontend/lib/client/http/request.ts:13-18` · class · ×27 files · ×37 uses

```ts
export class ApiError extends Error
```

A non-2xx answer: its status, and the `code` and `detail` where the backend's refusal names them.

**`apiClient`** · `src/frontend/lib/client/http/request.ts:138` · constant · ×27 files · ×238 uses

```ts
export const apiClient
```

The HTTP client typed by the backend's schema; read results through `dataOf`.

**`dataOf`** · `src/frontend/lib/client/http/request.ts:149-151` · function · ×24 files · ×219 uses

```ts
export async function dataOf<T>(call: Promise<ApiResult<T>>): Promise<T>
```

The body of a 2xx answer; any other status rejects with ApiError.

**`fetchBytes`** · `src/frontend/lib/client/http/bytes.ts:6-8` · function · ×6 files · ×6 uses

```ts
export async function fetchBytes(url: string, init: ApiInit = {}): Promise<Blob>
```

The bytes behind `url`, absolute (also `blob:` and `data:`) or a backend path from `/api` on. Rejects with `ApiError` on a non-2xx.

**`fileForm`** · `src/frontend/lib/client/http/request.ts:205-211` · function · ×6 files · ×6 uses

```ts
export function fileForm(file: File | Blob, filename?: string): { file: string }
```

The multipart body of an upload, the file under `file`.

**`currentConnectionPool`** · `src/frontend/lib/client/http/request.ts:45-47` · function · ×4 files · ×3 uses

```ts
export function currentConnectionPool(): number
```

**`leaveConnectionPool`** · `src/frontend/lib/client/http/request.ts:50-52` · function · ×4 files · ×3 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection. Does nothing when `pool` was left already.

**`relayedDataOf`** · `src/frontend/lib/client/http/request.ts:159-165` · function · ×3 files · ×19 uses

```ts
export async function relayedDataOf<T>(call: Promise<ApiResult<T>>): Promise<T>
```

`dataOf` for a relay to genai-host: a refusal rejects with ApiError carrying genai-host's message and code.

**`SSEStreamResult`** · `src/frontend/lib/client/http/sse.ts:9-12` · interface · ×2 files · ×2 uses

```ts
export interface SSEStreamResult
```

**`getDeviceId`** · `src/frontend/lib/client/http/deviceId.ts:7-13` · function · ×2 files · ×2 uses

```ts
export function getDeviceId(): string | undefined
```

Undefined when storage keeps nothing (server render, blocked storage).

**`post`** · `src/frontend/lib/client/http/request.ts:200-202` · function · ×2 files · ×2 uses

```ts
export async function post<T>(path: string, body: unknown, options: Pick<ApiInit, "retryOffline" | "keepalive"> = {}): Promise<T>
```

**`sseStream`** · `src/frontend/lib/client/http/request.ts:191-198` · function · ×2 files · ×2 uses

```ts
export function sseStream(path: string, body: Record<string, unknown>): SSEStreamResult
```

POSTs `body` as JSON and streams the events of the answer. Reading them throws `ApiError` on a non-2xx.

**`ApiInit`** · `src/frontend/lib/client/http/request.ts:65` · type · ×1 files · ×1 uses

```ts
export type ApiInit
```

- `retryOffline` sends also a POST again while the backend is unreachable: only for one that is safe to repeat
- `keepalive` lets a change the user made, such as a deletion or revocation, reach the backend while the page unloads

**`UnansweredRequestError`** · `src/frontend/lib/client/http/sse.ts:15` · class · ×1 files · ×1 uses

```ts
export class UnansweredRequestError extends TypeError
```

No answer came to the request that opens a stream: a stream that breaks once answered throws a plain `TypeError`.

**`applyToolCallEvent`** · `src/frontend/lib/client/http/streaming.ts:40-59` · function · ×1 files · ×1 uses

```ts
export function applyToolCallEvent(msg: Message, event: ToolCallEvent): void
```

Changes the tool calls of `msg` in place; progress or a result of a call it does not hold is dropped.

**`decodeChatStreamEvent`** · `src/frontend/lib/client/http/streaming.ts:18-37` · function · ×1 files · ×1 uses

```ts
export function decodeChatStreamEvent(event: SSEEvent): ChatStreamEvent | null
```

Null for an event name this app does not know, as a newer backend may send. Throws on malformed JSON.

**`deviceHeaders`** · `src/frontend/lib/client/http/deviceId.ts:15-18` · function · ×1 files · ×1 uses

```ts
export function deviceHeaders(): Record<string, string>
```

**`request`** · `src/frontend/lib/client/http/request.ts:182-184` · function · ×1 files · ×1 uses

```ts
export async function request<T>(path: string, options: ApiInit = {}): Promise<T>
```

The JSON answer of the backend route at `path`, which starts below `/api`.

**`sendUntyped`** · `src/frontend/lib/client/http/request.ts:172-177` · function · ×1 files · ×1 uses

```ts
export function sendUntyped<T>(url: string, init: ApiInit, parseAs: ParseAs): Promise<ApiResult<T>>
```

Sends `init` as given (its body already serialized) to `url`: an absolute URL, or a root-relative backend path.

**`settleRunningToolCalls`** · `src/frontend/lib/client/http/streaming.ts:62-80` · function · ×1 files · ×1 uses

```ts
export function settleRunningToolCalls(msg: Message, reason: string): void
```

Ends the tool calls of `msg` that still run as failed with `reason`, in place.
