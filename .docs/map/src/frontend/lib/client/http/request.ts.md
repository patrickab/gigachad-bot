# `src/frontend/lib/client/http/request.ts`

The layer's one HTTP client: `openapi-fetch` typed by the backend's schema (`generated/openapi.ts`), plus the transport…

## Directory

- [`src/frontend/lib/client/http/`](../http.md)

## Imports

- [`src/frontend/lib/client/generated/openapi.ts`](../generated/openapi.ts.md)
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
- [`src/frontend/lib/client/api/git.ts`](../api/git.ts.md)
- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/api/jupyter.ts`](../api/jupyter.ts.md)
- [`src/frontend/lib/client/api/latex.ts`](../api/latex.ts.md)
- [`src/frontend/lib/client/api/learn.ts`](../api/learn.ts.md)
- [`src/frontend/lib/client/api/memory.ts`](../api/memory.ts.md)
- [`src/frontend/lib/client/api/models.ts`](../api/models.ts.md)
- [`src/frontend/lib/client/api/pi.ts`](../api/pi.ts.md)
- [`src/frontend/lib/client/api/projects.ts`](../api/projects.ts.md)
- [`src/frontend/lib/client/api/shareLinks.ts`](../api/shareLinks.ts.md)
- [`src/frontend/lib/client/api/system.ts`](../api/system.ts.md)
- [`src/frontend/lib/client/api/threadWorkspace.ts`](../api/threadWorkspace.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](../api/threads.ts.md)
- [`src/frontend/lib/client/api/uploads.ts`](../api/uploads.ts.md)
- [`src/frontend/lib/client/api/workbench.ts`](../api/workbench.ts.md)
- [`src/frontend/lib/client/http/bytes.ts`](bytes.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`dataOf`](#interface-dataOf) | function | ×21 | ×152 | The body of a 2xx answer; any other status rejects with ApiError. | `src/frontend/lib/client/http/request.ts:158-160` |
| [`apiClient`](#interface-apiClient) | constant | ×20 | ×153 | The layer's one HTTP client, typed by the backend's schema; read results through `dataOf`. | `src/frontend/lib/client/http/request.ts:146` |
| [`ApiError`](#interface-ApiError) | class | ×16 | ×16 | Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and `detail`… | `src/frontend/lib/client/http/request.ts:20-25` |
| [`fileForm`](#interface-fileForm) | function | ×6 | ×7 |  | `src/frontend/lib/client/http/request.ts:220-225` |
| [`currentConnectionPool`](#interface-currentConnectionPool) | function | ×3 | ×2 |  | `src/frontend/lib/client/http/request.ts:55-57` |
| [`leaveConnectionPool`](#interface-leaveConnectionPool) | function | ×3 | ×2 | Send later requests over a fresh connection, once per stuck pool however many callers report it. | `src/frontend/lib/client/http/request.ts:60-62` |
| [`requestVoid`](#interface-requestVoid) | function | ×3 | ×6 | Like `request` for endpoints whose response body is not read. | `src/frontend/lib/client/http/request.ts:183-185` |
| [`jsonInit`](#interface-jsonInit) | function | ×2 | ×3 | `body` as a JSON request; the transport gzips it when large. | `src/frontend/lib/client/http/request.ts:188-190` |
| [`post`](#interface-post) | function | ×2 | ×2 | `retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request. | `src/frontend/lib/client/http/request.ts:203-205` |
| [`sseStream`](#interface-sseStream) | function | ×2 | ×2 | POSTs `body` as JSON and streams the SSE response; a non-2xx rejects with ApiError. | `src/frontend/lib/client/http/request.ts:193-200` |
| [`ApiInit`](#interface-ApiInit) | type | ×1 | ×1 | `retryOffline` sends a POST again too when the backend was unreachable: only for one that is safe to repeat. | `src/frontend/lib/client/http/request.ts:74` |
| [`request`](#interface-request) | function | ×1 | ×1 |  | `src/frontend/lib/client/http/request.ts:178-180` |
| [`sendUntyped`](#interface-sendUntyped) | function | ×1 | ×1 | Sends `init` as given (its body already serialized) to `url`: an absolute URL, or a root-relative backend path. | `src/frontend/lib/client/http/request.ts:168-173` |
| [`del`](#interface-del) | function | ×0 | ×0 |  | `src/frontend/lib/client/http/request.ts:215-218` |
| [`patch`](#interface-patch) | function | ×0 | ×0 |  | `src/frontend/lib/client/http/request.ts:211-213` |
| [`put`](#interface-put) | function | ×0 | ×0 |  | `src/frontend/lib/client/http/request.ts:207-209` |

<a id="interface-dataOf"></a>

**`dataOf`** · `src/frontend/lib/client/http/request.ts:158-160` · function · ×21 files · ×152 uses

```ts
export async function dataOf<T>(call: Promise<ApiResult<T>>): Promise<T>
```

The body of a 2xx answer; any other status rejects with ApiError.

<a id="interface-apiClient"></a>

**`apiClient`** · `src/frontend/lib/client/http/request.ts:146` · constant · ×20 files · ×153 uses

```ts
export const apiClient
```

The layer's one HTTP client, typed by the backend's schema; read results through `dataOf`.

<a id="interface-ApiError"></a>

**`ApiError`** · `src/frontend/lib/client/http/request.ts:20-25` · class · ×16 files · ×16 uses

```ts
export class ApiError extends Error
```

Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
`detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).

<a id="interface-fileForm"></a>

**`fileForm`** · `src/frontend/lib/client/http/request.ts:220-225` · function · ×6 files · ×7 uses

```ts
export function fileForm(file: File | Blob, filename?: string): FormData
```

<a id="interface-currentConnectionPool"></a>

**`currentConnectionPool`** · `src/frontend/lib/client/http/request.ts:55-57` · function · ×3 files · ×2 uses

```ts
export function currentConnectionPool(): number
```

<a id="interface-leaveConnectionPool"></a>

**`leaveConnectionPool`** · `src/frontend/lib/client/http/request.ts:60-62` · function · ×3 files · ×2 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection, once per stuck pool however many callers report it.

<a id="interface-requestVoid"></a>

**`requestVoid`** · `src/frontend/lib/client/http/request.ts:183-185` · function · ×3 files · ×6 uses

```ts
export async function requestVoid(path: string, init: ApiInit = {}): Promise<void>
```

Like `request` for endpoints whose response body is not read.

<a id="interface-jsonInit"></a>

**`jsonInit`** · `src/frontend/lib/client/http/request.ts:188-190` · function · ×2 files · ×3 uses

```ts
export async function jsonInit(method: string, body: unknown, headers: Record<string, string> = {}): Promise<RequestInit>
```

`body` as a JSON request; the transport gzips it when large.

<a id="interface-post"></a>

**`post`** · `src/frontend/lib/client/http/request.ts:203-205` · function · ×2 files · ×2 uses

```ts
export async function post<T>(path: string, body: unknown, options: { retryOffline?: boolean } = {}): Promise<T>
```

`retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request.

<a id="interface-sseStream"></a>

**`sseStream`** · `src/frontend/lib/client/http/request.ts:193-200` · function · ×2 files · ×2 uses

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

<a id="interface-request"></a>

**`request`** · `src/frontend/lib/client/http/request.ts:178-180` · function · ×1 files · ×1 uses

```ts
export async function request<T>(path: string, options: ApiInit = {}): Promise<T>
```

<a id="interface-sendUntyped"></a>

**`sendUntyped`** · `src/frontend/lib/client/http/request.ts:168-173` · function · ×1 files · ×1 uses

```ts
export function sendUntyped<T>(url: string, init: ApiInit, parseAs: ParseAs): Promise<ApiResult<T>>
```

Sends `init` as given (its body already serialized) to `url`: an absolute URL, or a root-relative backend path.

<a id="interface-del"></a>

**`del`** · `src/frontend/lib/client/http/request.ts:215-218` · function · ×0 files · ×0 uses

```ts
export function del<T>(path: string): Promise<T>
```

<a id="interface-patch"></a>

**`patch`** · `src/frontend/lib/client/http/request.ts:211-213` · function · ×0 files · ×0 uses

```ts
export async function patch<T>(path: string, body: unknown): Promise<T>
```

<a id="interface-put"></a>

**`put`** · `src/frontend/lib/client/http/request.ts:207-209` · function · ×0 files · ×0 uses

```ts
export async function put<T>(path: string, body: unknown, headers: Record<string, string> = {}): Promise<T>
```
