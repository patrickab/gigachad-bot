# `src/frontend/lib/client/http/request.ts`

The data layer's one HTTP client to the backend, with typed calls, retries while it restarts and uniform errors.

Every HTTP request of the data layer passes here, its event streams and WebSockets do not, so a backend restart or a stale connection does not surface as a failure in each feature. Calls are typed from the backend's generated API schema; untyped helpers over the same transport serve event-stream replies, other URLs and some routes the schema does cover.

Consumes:
- The generated schema types, which must match the backend
- The platform's API base, its optional marks for the performance records, and the device id

Provides:
- A rejected `ApiError` for every non-2xx answer, with message, code and detail read from FastAPI's `detail`
- For relays to genai-host, an `ApiError` carrying the message and code of its plain `{code, message}` refusal
- Requests that wait out an unreachable backend for up to 30 s

Invariants:
- Only idempotent methods, or a POST marked `retryOffline`, are sent again after a network failure
- The transport sends the init that was built, not the Request object: the body stays unread for a retry, form data keeps its boundary and stubbed `fetch` sees strings
- The device header is added again on each attempt; the performance marks are asked for once per request, so retries share one trace
- The performance marks are asked for after any compression, right before `fetch`: the request timings give a fetch to the last trace handed out before it

State:
- A module-level connection-pool counter whose parity selects the credentials mode

Facts:
- Switching the credentials mode is a deliberate trick: the browser pools credentialed and uncredentialed requests apart, which escapes an HTTP/2 connection Tailscale Serve dropped without a reset
- A chat stream's POST is retried: at worst a reply is generated twice
- A call passes `keepalive` so that a change the user made, such as a deletion or revocation, reaches the backend while the page unloads
- The generated schema types a multipart file part as a string, so the upload form is cast here once and callers pass it as the typed body
- JSON bodies from 2 Ki characters on are gzipped, which the backend must inflate; a `keepalive` body is not, because the page can be gone before compression ends
- Requests that are not compressed reach `fetch` in the caller's tick, which callers and tests rely on
- Only `fetch`'s TypeError counts as offline; an abort ends the retry at once
- The retry window counts from the first failure, not from the request's start, because a stale HTTP/2 connection behind Tailscale can take longer than the window to fail

## Directory

- [`src/frontend/lib/client/http/`](../http.md)

## Imports

- [`src/frontend/lib/client/http/deviceId.ts`](deviceId.ts.md)
- [`src/frontend/lib/client/http/sse.ts`](sse.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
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
- [`src/frontend/lib/client/api/perf.ts`](../api/perf.ts.md)
- [`src/frontend/lib/client/api/pi.ts`](../api/pi.ts.md)
- [`src/frontend/lib/client/api/plugins.ts`](../api/plugins.ts.md)
- [`src/frontend/lib/client/api/projects.ts`](../api/projects.ts.md)
- [`src/frontend/lib/client/api/repoMap.ts`](../api/repoMap.ts.md)
- [`src/frontend/lib/client/api/schedules.ts`](../api/schedules.ts.md)
- [`src/frontend/lib/client/api/shareLinks.ts`](../api/shareLinks.ts.md)
- [`src/frontend/lib/client/api/system.ts`](../api/system.ts.md)
- [`src/frontend/lib/client/api/threadWorkspace.ts`](../api/threadWorkspace.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](../api/threads.ts.md)
- [`src/frontend/lib/client/api/uploads.ts`](../api/uploads.ts.md)
- [`src/frontend/lib/client/api/vaultAccess.ts`](../api/vaultAccess.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](../api/workbench.ts.md)
- [`src/frontend/lib/client/api/zettelkasten.ts`](../api/zettelkasten.ts.md)
- [`src/frontend/lib/client/http/bytes.ts`](bytes.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](../state/resources.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ApiError`](#interface-ApiError) | class | ×27 | ×37 | A non-2xx answer: its status, and the `code` and `detail` where the backend's refusal names them. | `src/frontend/lib/client/http/request.ts:13-18` |
| [`apiClient`](#interface-apiClient) | constant | ×27 | ×241 | The HTTP client typed by the backend's schema; read results through `dataOf`. | `src/frontend/lib/client/http/request.ts:138` |
| [`dataOf`](#interface-dataOf) | function | ×25 | ×223 | The body of a 2xx answer; any other status rejects with ApiError. | `src/frontend/lib/client/http/request.ts:149-151` |
| [`fileForm`](#interface-fileForm) | function | ×6 | ×6 | The multipart body of an upload, the file under `file`. | `src/frontend/lib/client/http/request.ts:205-211` |
| [`currentConnectionPool`](#interface-currentConnectionPool) | function | ×4 | ×3 |  | `src/frontend/lib/client/http/request.ts:45-47` |
| [`leaveConnectionPool`](#interface-leaveConnectionPool) | function | ×4 | ×3 | Send later requests over a fresh connection. Does nothing when `pool` was left already. | `src/frontend/lib/client/http/request.ts:50-52` |
| [`relayedDataOf`](#interface-relayedDataOf) | function | ×3 | ×19 | `dataOf` for a relay to genai-host: a refusal rejects with ApiError carrying genai-host's message and code. | `src/frontend/lib/client/http/request.ts:159-165` |
| [`post`](#interface-post) | function | ×2 | ×2 |  | `src/frontend/lib/client/http/request.ts:200-202` |
| [`sendUntyped`](#interface-sendUntyped) | function | ×2 | ×2 | Sends `init` as given (its body already serialized) to `url`: an absolute URL, or a root-relative backend path. | `src/frontend/lib/client/http/request.ts:172-177` |
| [`sseStream`](#interface-sseStream) | function | ×2 | ×2 | POSTs `body` as JSON and streams the events of the answer. Reading them throws `ApiError` on a non-2xx. | `src/frontend/lib/client/http/request.ts:191-198` |
| [`ApiInit`](#interface-ApiInit) | type | ×1 | ×1 | - `retryOffline` sends also a POST again while the backend is unreachable: only for one that is safe to repeat | `src/frontend/lib/client/http/request.ts:65` |
| [`request`](#interface-request) | function | ×1 | ×1 | The JSON answer of the backend route at `path`, which starts below `/api`. | `src/frontend/lib/client/http/request.ts:182-184` |

<a id="interface-ApiError"></a>

**`ApiError`** · `src/frontend/lib/client/http/request.ts:13-18` · class · ×27 files · ×37 uses

```ts
export class ApiError extends Error
```

A non-2xx answer: its status, and the `code` and `detail` where the backend's refusal names them.

<a id="interface-apiClient"></a>

**`apiClient`** · `src/frontend/lib/client/http/request.ts:138` · constant · ×27 files · ×241 uses

```ts
export const apiClient
```

The HTTP client typed by the backend's schema; read results through `dataOf`.

<a id="interface-dataOf"></a>

**`dataOf`** · `src/frontend/lib/client/http/request.ts:149-151` · function · ×25 files · ×223 uses

```ts
export async function dataOf<T>(call: Promise<ApiResult<T>>): Promise<T>
```

The body of a 2xx answer; any other status rejects with ApiError.

<a id="interface-fileForm"></a>

**`fileForm`** · `src/frontend/lib/client/http/request.ts:205-211` · function · ×6 files · ×6 uses

```ts
export function fileForm(file: File | Blob, filename?: string): { file: string }
```

The multipart body of an upload, the file under `file`.

<a id="interface-currentConnectionPool"></a>

**`currentConnectionPool`** · `src/frontend/lib/client/http/request.ts:45-47` · function · ×4 files · ×3 uses

```ts
export function currentConnectionPool(): number
```

<a id="interface-leaveConnectionPool"></a>

**`leaveConnectionPool`** · `src/frontend/lib/client/http/request.ts:50-52` · function · ×4 files · ×3 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection. Does nothing when `pool` was left already.

<a id="interface-relayedDataOf"></a>

**`relayedDataOf`** · `src/frontend/lib/client/http/request.ts:159-165` · function · ×3 files · ×19 uses

```ts
export async function relayedDataOf<T>(call: Promise<ApiResult<T>>): Promise<T>
```

`dataOf` for a relay to genai-host: a refusal rejects with ApiError carrying genai-host's message and code.

<a id="interface-post"></a>

**`post`** · `src/frontend/lib/client/http/request.ts:200-202` · function · ×2 files · ×2 uses

```ts
export async function post<T>(path: string, body: unknown, options: Pick<ApiInit, "retryOffline" | "keepalive"> = {}): Promise<T>
```

<a id="interface-sendUntyped"></a>

**`sendUntyped`** · `src/frontend/lib/client/http/request.ts:172-177` · function · ×2 files · ×2 uses

```ts
export function sendUntyped<T>(url: string, init: ApiInit, parseAs: ParseAs): Promise<ApiResult<T>>
```

Sends `init` as given (its body already serialized) to `url`: an absolute URL, or a root-relative backend path.

<a id="interface-sseStream"></a>

**`sseStream`** · `src/frontend/lib/client/http/request.ts:191-198` · function · ×2 files · ×2 uses

```ts
export function sseStream(path: string, body: Record<string, unknown>): SSEStreamResult
```

POSTs `body` as JSON and streams the events of the answer. Reading them throws `ApiError` on a non-2xx.

<a id="interface-ApiInit"></a>

**`ApiInit`** · `src/frontend/lib/client/http/request.ts:65` · type · ×1 files · ×1 uses

```ts
export type ApiInit
```

- `retryOffline` sends also a POST again while the backend is unreachable: only for one that is safe to repeat
- `keepalive` lets a change the user made, such as a deletion or revocation, reach the backend while the page unloads

<a id="interface-request"></a>

**`request`** · `src/frontend/lib/client/http/request.ts:182-184` · function · ×1 files · ×1 uses

```ts
export async function request<T>(path: string, options: ApiInit = {}): Promise<T>
```

The JSON answer of the backend route at `path`, which starts below `/api`.
