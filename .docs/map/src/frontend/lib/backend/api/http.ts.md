# `src/frontend/lib/backend/api/http.ts`

Fetch core shared by every route family: base URL, device headers, status checks, JSON and SSE bodies.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/config.ts`](../config.ts.md)
- [`src/frontend/lib/backend/deviceId.ts`](../deviceId.ts.md)
- [`src/frontend/lib/backend/sse.ts`](../sse.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/architecture.ts`](architecture.ts.md)
- [`src/frontend/lib/backend/api/canvases.ts`](canvases.ts.md)
- [`src/frontend/lib/backend/api/chat.ts`](chat.ts.md)
- [`src/frontend/lib/backend/api/decisions.ts`](decisions.ts.md)
- [`src/frontend/lib/backend/api/documents.ts`](documents.ts.md)
- [`src/frontend/lib/backend/api/factory.ts`](factory.ts.md)
- [`src/frontend/lib/backend/api/fileroots.ts`](fileroots.ts.md)
- [`src/frontend/lib/backend/api/git.ts`](git.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)
- [`src/frontend/lib/backend/api/jupyter.ts`](jupyter.ts.md)
- [`src/frontend/lib/backend/api/latex.ts`](latex.ts.md)
- [`src/frontend/lib/backend/api/learn.ts`](learn.ts.md)
- [`src/frontend/lib/backend/api/memory.ts`](memory.ts.md)
- [`src/frontend/lib/backend/api/models.ts`](models.ts.md)
- [`src/frontend/lib/backend/api/pi.ts`](pi.ts.md)
- [`src/frontend/lib/backend/api/projects.ts`](projects.ts.md)
- [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md)
- [`src/frontend/lib/backend/api/system.ts`](system.ts.md)
- [`src/frontend/lib/backend/api/threads.ts`](threads.ts.md)
- [`src/frontend/lib/backend/api/uploads.ts`](uploads.ts.md)
- [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`request`](#interface-request) | function | ×20 | ×77 |  | `src/frontend/lib/backend/api/http.ts:109-112` |
| [`ApiError`](#interface-ApiError) | class | ×15 | ×14 | Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and `detail`… | `src/frontend/lib/backend/api/http.ts:11-16` |
| [`post`](#interface-post) | function | ×15 | ×45 | `retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request. | `src/frontend/lib/backend/api/http.ts:138-140` |
| [`del`](#interface-del) | function | ×9 | ×11 |  | `src/frontend/lib/backend/api/http.ts:150-153` |
| [`fileForm`](#interface-fileForm) | function | ×6 | ×7 |  | `src/frontend/lib/backend/api/http.ts:155-160` |
| [`put`](#interface-put) | function | ×4 | ×8 |  | `src/frontend/lib/backend/api/http.ts:142-144` |
| [`requestVoid`](#interface-requestVoid) | function | ×4 | ×8 | Like `request` for endpoints whose response body is not read. | `src/frontend/lib/backend/api/http.ts:115-117` |
| [`currentConnectionPool`](#interface-currentConnectionPool) | function | ×3 | ×2 |  | `src/frontend/lib/backend/api/http.ts:52-54` |
| [`jsonInit`](#interface-jsonInit) | function | ×3 | ×4 | `body` as a JSON request, gzipped when large: a long chat's save resends every message, the backend inflates it… | `src/frontend/lib/backend/api/http.ts:123-129` |
| [`leaveConnectionPool`](#interface-leaveConnectionPool) | function | ×3 | ×2 | Send later requests over a fresh connection, once per stuck pool however many callers report it. | `src/frontend/lib/backend/api/http.ts:57-59` |
| [`patch`](#interface-patch) | function | ×2 | ×4 |  | `src/frontend/lib/backend/api/http.ts:146-148` |
| [`sseStream`](#interface-sseStream) | function | ×2 | ×2 | POSTs `body` as JSON and streams the SSE response. | `src/frontend/lib/backend/api/http.ts:132-135` |
| [`ApiInit`](#interface-ApiInit) | type | ×0 | ×0 | `retryOffline` sends a POST again too when the backend was unreachable: only for one that is safe to repeat. | `src/frontend/lib/backend/api/http.ts:69` |

<a id="interface-request"></a>

**`request`** · `src/frontend/lib/backend/api/http.ts:109-112` · function · ×20 files · ×77 uses

```ts
export async function request<T>(path: string, options?: ApiInit): Promise<T>
```

<a id="interface-ApiError"></a>

**`ApiError`** · `src/frontend/lib/backend/api/http.ts:11-16` · class · ×15 files · ×14 uses

```ts
export class ApiError extends Error
```

Carries the HTTP status so callers can tell a stale-revision rejection from a real failure, and the `code` and
`detail` of a `{detail: {code, message, detail?}}` body (the factory core's refusals).

<a id="interface-post"></a>

**`post`** · `src/frontend/lib/backend/api/http.ts:138-140` · function · ×15 files · ×45 uses

```ts
export async function post<T>(path: string, body: unknown, options: { retryOffline?: boolean } = {}): Promise<T>
```

`retryOffline`: the POST is safe to repeat, so it waits out an unreachable backend like an idempotent request.

<a id="interface-del"></a>

**`del`** · `src/frontend/lib/backend/api/http.ts:150-153` · function · ×9 files · ×11 uses

```ts
export function del<T>(path: string): Promise<T>
```

<a id="interface-fileForm"></a>

**`fileForm`** · `src/frontend/lib/backend/api/http.ts:155-160` · function · ×6 files · ×7 uses

```ts
export function fileForm(file: File | Blob, filename?: string): FormData
```

<a id="interface-put"></a>

**`put`** · `src/frontend/lib/backend/api/http.ts:142-144` · function · ×4 files · ×8 uses

```ts
export async function put<T>(path: string, body: unknown, headers: Record<string, string> = {}): Promise<T>
```

<a id="interface-requestVoid"></a>

**`requestVoid`** · `src/frontend/lib/backend/api/http.ts:115-117` · function · ×4 files · ×8 uses

```ts
export async function requestVoid(path: string, init?: ApiInit): Promise<void>
```

Like `request` for endpoints whose response body is not read.

<a id="interface-currentConnectionPool"></a>

**`currentConnectionPool`** · `src/frontend/lib/backend/api/http.ts:52-54` · function · ×3 files · ×2 uses

```ts
export function currentConnectionPool(): number
```

<a id="interface-jsonInit"></a>

**`jsonInit`** · `src/frontend/lib/backend/api/http.ts:123-129` · function · ×3 files · ×4 uses

```ts
export async function jsonInit(method: string, body: unknown, headers: Record<string, string> = {}): Promise<RequestInit>
```

`body` as a JSON request, gzipped when large: a long chat's save resends every message, the backend inflates it (`TransferMiddleware`).

<a id="interface-leaveConnectionPool"></a>

**`leaveConnectionPool`** · `src/frontend/lib/backend/api/http.ts:57-59` · function · ×3 files · ×2 uses

```ts
export function leaveConnectionPool(pool: number): void
```

Send later requests over a fresh connection, once per stuck pool however many callers report it.

<a id="interface-patch"></a>

**`patch`** · `src/frontend/lib/backend/api/http.ts:146-148` · function · ×2 files · ×4 uses

```ts
export async function patch<T>(path: string, body: unknown): Promise<T>
```

<a id="interface-sseStream"></a>

**`sseStream`** · `src/frontend/lib/backend/api/http.ts:132-135` · function · ×2 files · ×2 uses

```ts
export function sseStream(path: string, body: Record<string, unknown>): SSEStreamResult
```

POSTs `body` as JSON and streams the SSE response.

<a id="interface-ApiInit"></a>

**`ApiInit`** · `src/frontend/lib/backend/api/http.ts:69` · type · ×0 files · ×0 uses

```ts
export type ApiInit
```

`retryOffline` sends a POST again too when the backend was unreachable: only for one that is safe to repeat.
