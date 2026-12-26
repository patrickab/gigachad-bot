# `src/frontend/lib/client/http/request.ts`

The data layer's one HTTP client to the backend, with typed calls, retries while it restarts and uniform errors.

Every HTTP request of the data layer passes here, its event streams and WebSockets do not, so a backend restart or a stale connection does not surface as a failure in each feature. Calls are typed from the backend's generated API schema; untyped helpers over the same transport serve event-stream replies, other URLs and some routes the schema does cover.

Consumes:
- The generated schema types, which must match the backend
- The platform's API base and the device id

Provides:
- A rejected `ApiError` for every non-2xx answer, with message, code and detail read from FastAPI's `detail`
- For relays to genai-host, an `ApiError` carrying the message and code of its plain `{code, message}` refusal
- Requests that wait out an unreachable backend for up to 30 s

Invariants:
- Only idempotent methods, or a POST marked `retryOffline`, are sent again after a network failure
- The transport sends the init that was built, not the Request object: the body stays unread for a retry, form data keeps its boundary and stubbed `fetch` sees strings
- The device header is added again on each attempt

State:
- A module-level connection-pool counter whose parity selects the credentials mode

Facts:
- Switching the credentials mode is a deliberate trick: the browser pools credentialed and uncredentialed requests apart, which escapes an HTTP/2 connection Tailscale Serve dropped without a reset
- A chat stream's POST is retried: at worst a reply is generated twice
- JSON bodies from 2 Ki characters on are gzipped, which the backend must inflate
- Requests that are not compressed reach `fetch` in the caller's tick, which callers and tests rely on
- Only `fetch`'s TypeError counts as offline; an abort ends the retry at once

## Directory

- [`src/frontend/lib/client/http/`](../http.md)

## Imports

- [`src/frontend/lib/client/http/deviceId.ts`](deviceId.ts.md)
- [`src/frontend/lib/client/http/sse.ts`](sse.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/client/api/architecture.ts`](../api/architecture.ts.md)
- [`src/frontend/lib/client/api/canvases.ts`](../api/canvases.ts.md)
- [`src/frontend/lib/client/api/chat.ts`](../api/chat.ts.md)
- [`src/frontend/lib/client/api/decisions.ts`](../api/decisions.ts.md)
- [`src/frontend/lib/client/api/documents.ts`](../api/documents.ts.md)
- [`src/frontend/lib/client/api/factory.ts`](../api/factory.ts.md)
- [`src/frontend/lib/client/api/fileroots.ts`](../api/fileroots.ts.md)
- [`src/frontend/lib/client/api/findings.ts`](../api/findings.ts.md)
- [`src/frontend/lib/client/api/git.ts`](../api/git.ts.md)
- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/api/jupyter.ts`](../api/jupyter.ts.md)
- [`src/frontend/lib/client/api/latex.ts`](../api/latex.ts.md)
- [`src/frontend/lib/client/api/library.ts`](../api/library.ts.md)
- [`src/frontend/lib/client/api/logins.ts`](../api/logins.ts.md)
- [`src/frontend/lib/client/api/memory.ts`](../api/memory.ts.md)
- [`src/frontend/lib/client/api/models.ts`](../api/models.ts.md)
- [`src/frontend/lib/client/api/pi.ts`](../api/pi.ts.md)
- [`src/frontend/lib/client/api/plugins.ts`](../api/plugins.ts.md)
- [`src/frontend/lib/client/api/projects.ts`](../api/projects.ts.md)
- [`src/frontend/lib/client/api/shareLinks.ts`](../api/shareLinks.ts.md)
- [`src/frontend/lib/client/api/system.ts`](../api/system.ts.md)
- [`src/frontend/lib/client/api/threadWorkspace.ts`](../api/threadWorkspace.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](../api/threads.ts.md)
- [`src/frontend/lib/client/api/uploads.ts`](../api/uploads.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](../api/workbench.ts.md)
- [`src/frontend/lib/client/api/zettelkasten.ts`](../api/zettelkasten.ts.md)
- [`src/frontend/lib/client/http/bytes.ts`](bytes.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../state/resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`apiClient`](#interface-apiClient) | constant | ×25 | ×212 | The layer's one HTTP client, typed by the backend's schema; read results through `dataOf`. | `src/frontend/lib/client/http/request.ts:146` |
| [`ApiError`](#interface-ApiError) | class | ×23 | ×32 | Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and `detail`… | `src/frontend/lib/client/http/request.ts:20-25` |
| [`dataOf`](#interface-dataOf) | function | ×23 | ×195 | The body of a 2xx answer; any other status rejects with ApiError. | `src/frontend/lib/client/http/request.ts:158-160` |
| [`fileForm`](#interface-fileForm) | function | ×6 | ×6 |  | `src/frontend/lib/client/http/request.ts:216-221` |
| [`currentConnectionPool`](#interface-currentConnectionPool) | function | ×4 | ×3 |  | `src/frontend/lib/client/http/request.ts:55-57` |
| [`leaveConnectionPool`](#interface-leaveConnectionPool) | function | ×4 | ×3 | Send later requests over a fresh connection, once per stuck pool however many callers report it. | `src/frontend/lib/client/http/request.ts:60-62` |
| [`relayedDataOf`](#interface-relayedDataOf) | function | ×3 | ×18 | `dataOf` for a relay to genai-host: a refusal rejects with ApiError carrying genai-host's message and code. | `src/frontend/lib/client/http/request.ts:168-174` |
| [`sseStream`](#interface-sseStream) | function | ×2 | ×2 | POSTs `body` as JSON and streams the SSE response; a non-2xx rejects with ApiError. | `src/frontend/lib/client/http/request.ts:202-209` |
| [`ApiInit`](#interface-ApiInit) | type | ×1 | ×1 | `retryOffline` sends a POST again too when the backend was unreachable: only for one that is safe to repeat. | `src/frontend/lib/client/http/request.ts:74` |
| [`post`](#interface-post) | function | ×1 | ×1 | `retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request. | `src/frontend/lib/client/http/request.ts:212-214` |
| [`request`](#interface-request) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/request.ts:192-194` |
| [`sendUntyped`](#interface-sendUntyped) | function | ×1 | ×1 | Sends `init` as given (its body already serialized) to `url`: an absolute URL, or a root-relative backend path. | `src/frontend/lib/client/http/request.ts:182-187` |

<a id="interface-apiClient"></a>

**`apiClient`** · `src/frontend/lib/client/http/request.ts:146` · constant · ×25 files · ×212 uses

```ts
export const apiClient
```

The layer's one HTTP client, typed by the backend's schema; read results through `dataOf`.

<a id="interface-ApiError"></a>

**`ApiError`** · `src/frontend/lib/client/http/request.ts:20-25` · class · ×23 files · ×32 uses

```ts
export class ApiError extends Error
```

Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
`detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).

<a id="interface-dataOf"></a>

**`dataOf`** · `src/frontend/lib/client/http/request.ts:158-160` · function · ×23 files · ×195 uses

```ts
export async function dataOf<T>(call: Promise<ApiResult<T>>): Promise<T>
```

The body of a 2xx answer; any other status rejects with ApiError.

<a id="interface-fileForm"></a>

**`fileForm`** · `src/frontend/lib/client/http/request.ts:216-221` · function · ×6 files · ×6 uses

```ts
export function fileForm(file: File | Blob, filename?: string): FormData
```

<a id="interface-currentConnectionPool"></a>

**`currentConnectionPool`** · `src/frontend/lib/client/http/request.ts:55-57` · function · ×4 files · ×3 uses

```ts
export function currentConnectionPool(): number
```

<a id="interface-leaveConnectionPool"></a>

**`leaveConnectionPool`** · `src/frontend/lib/client/http/request.ts:60-62` · function · ×4 files · ×3 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection, once per stuck pool however many callers report it.

<a id="interface-relayedDataOf"></a>

**`relayedDataOf`** · `src/frontend/lib/client/http/request.ts:168-174` · function · ×3 files · ×18 uses

```ts
export async function relayedDataOf<T>(call: Promise<ApiResult<T>>): Promise<T>
```

`dataOf` for a relay to genai-host: a refusal rejects with ApiError carrying genai-host's message and code.

<a id="interface-sseStream"></a>

**`sseStream`** · `src/frontend/lib/client/http/request.ts:202-209` · function · ×2 files · ×2 uses

```ts
export function sseStream(path: string, body: Record<string, unknown>): SSEStreamResult
```

POSTs `body` as JSON and streams the SSE response; a non-2xx rejects with ApiError.

<a id="interface-ApiInit"></a>

**`ApiInit`** · `src/frontend/lib/client/http/request.ts:74` · type · ×1 files · ×1 uses

```ts
export type ApiInit
```

`retryOffline` sends a POST again too when the backend was unreachable: only for one that is safe to repeat.

<a id="interface-post"></a>

**`post`** · `src/frontend/lib/client/http/request.ts:212-214` · function · ×1 files · ×1 uses

```ts
export async function post<T>(path: string, body: unknown, options: { retryOffline?: boolean } = {}): Promise<T>
```

`retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request.

<a id="interface-request"></a>

**`request`** · `src/frontend/lib/client/http/request.ts:192-194` · function · ×1 files · ×1 uses

```ts
export async function request<T>(path: string, options: ApiInit = {}): Promise<T>
```

<a id="interface-sendUntyped"></a>

**`sendUntyped`** · `src/frontend/lib/client/http/request.ts:182-187` · function · ×1 files · ×1 uses

```ts
export function sendUntyped<T>(url: string, init: ApiInit, parseAs: ParseAs): Promise<ApiResult<T>>
```

Sends `init` as given (its body already serialized) to `url`: an absolute URL, or a root-relative backend path.
