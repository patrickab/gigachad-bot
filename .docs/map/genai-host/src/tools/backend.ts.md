# `genai-host/src/tools/backend.ts`

The one authenticated request function by which genai-host calls the Python backend, and the store of typed-in secrets.

The agent tools run in genai-host, but threads, secrets, plugins and workspaces belong to the backend. The file also receives the opposite direction for one case: secrets the user typed in as a value, which the backend pushes here.

Consumes:
- The backend's /api/internal/tools routes at GIGACHAD_BACKEND_URL, authorised with genai-host's full token

Provides:
- Requests whose refusals carry the backend's HTTP status
- The same request function without the secret routes, which is what tool modules get
- A check that tells a refused connection from other failures
- PUT /tools/secret-values/{requestId}, by which the backend hands over a secret answered by value

Invariants:
- No secret value may be logged or put into an error message
- A tool's request is refused by its normalised, decoded path, so another spelling of a secret route does not get through

State:
- Secrets answered by value, by request id, in memory: after a restart of genai-host such a handle no longer resolves

Facts:
- Answer types are the caller's claim: nothing checks the shape of an answer
- The secret-values route checks no token itself: server.ts mounts it behind the full token
- A backend route that answers secret values outside /secrets/ would be open to every tool module

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`deploy/addresses.json`](../../../deploy/addresses.json.md)
- [`genai-host/src/auth.ts`](../auth.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/engine/threadSetup.ts`](../engine/threadSetup.ts.md)
- [`genai-host/src/gateway/completionBridge.ts`](../gateway/completionBridge.ts.md)
- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/browser.ts`](browser.ts.md)
- [`genai-host/src/tools/childSessions.ts`](childSessions.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/plot.ts`](plot.ts.md)
- [`genai-host/src/tools/schedule.ts`](schedule.ts.md)
- [`genai-host/src/tools/sessionLog.ts`](sessionLog.ts.md)
- [`genai-host/src/tools/widget.ts`](widget.ts.md)
- [`genai-host/src/tools/workspace.ts`](workspace.ts.md)
- [`genai-host/src/tools/zettelkasten.ts`](zettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`threadPath`](#interface-threadPath) | function | ×9 | ×18 |  | `genai-host/src/tools/backend.ts:68-70` |
| [`BackendError`](#interface-BackendError) | class | ×7 | ×13 | A backend answer other than success; `detail` is the backend's text without the route. | `genai-host/src/tools/backend.ts:18-26` |
| [`BackendRequest`](#interface-BackendRequest) | type | ×5 | ×7 | Calls `path` below `/api/internal/tools` and answers its JSON, unchecked against `Answer`, undefined for no content.… | `genai-host/src/tools/backend.ts:37-41` |
| [`createBackendRequest`](#interface-createBackendRequest) | function | ×3 | ×3 |  | `genai-host/src/tools/backend.ts:43-57` |
| [`isConnectionRefused`](#interface-isConnectionRefused) | function | ×2 | ×2 | Whether the backend got no request because nothing listens at its address, as during its restart. | `genai-host/src/tools/backend.ts:29-31` |
| [`SecretValues`](#interface-SecretValues) | class | ×1 | ×2 | Secrets the backend pushed by value, held in memory only: a restart of genai-host loses them. No value is ever logged. | `genai-host/src/tools/backend.ts:79-98` |
| [`withoutSecretRoutes`](#interface-withoutSecretRoutes) | function | ×1 | ×1 | `request` refusing the routes that answer secret values: a tool gets those through `ToolDeps.secrets`, which checks its… | `genai-host/src/tools/backend.ts:60-66` |
| [`BACKEND_URL`](#interface-BACKEND_URL) | constant | ×0 | ×0 |  | `genai-host/src/tools/backend.ts:10` |

<a id="interface-threadPath"></a>

**`threadPath`** · `genai-host/src/tools/backend.ts:68-70` · function · ×9 files · ×18 uses

```ts
export function threadPath(threadId: string, route: string): string
```

<a id="interface-BackendError"></a>

**`BackendError`** · `genai-host/src/tools/backend.ts:18-26` · class · ×7 files · ×13 uses

```ts
export class BackendError extends Error
```

A backend answer other than success; `detail` is the backend's text without the route.

<a id="interface-BackendRequest"></a>

**`BackendRequest`** · `genai-host/src/tools/backend.ts:37-41` · type · ×5 files · ×7 uses

```ts
export type BackendRequest
```

Calls `path` below `/api/internal/tools` and answers its JSON, unchecked against `Answer`, undefined for no content.
Any status but success rejects with `BackendError`.

<a id="interface-createBackendRequest"></a>

**`createBackendRequest`** · `genai-host/src/tools/backend.ts:43-57` · function · ×3 files · ×3 uses

```ts
export function createBackendRequest(token: string, baseUrl: string = BACKEND_URL): BackendRequest
```

<a id="interface-isConnectionRefused"></a>

**`isConnectionRefused`** · `genai-host/src/tools/backend.ts:29-31` · function · ×2 files · ×2 uses

```ts
export function isConnectionRefused(error: unknown): boolean
```

Whether the backend got no request because nothing listens at its address, as during its restart.

<a id="interface-SecretValues"></a>

**`SecretValues`** · `genai-host/src/tools/backend.ts:79-98` · class · ×1 files · ×2 uses

```ts
export class SecretValues
```

Secrets the backend pushed by value, held in memory only: a restart of genai-host loses them. No value is ever logged.

<a id="interface-withoutSecretRoutes"></a>

**`withoutSecretRoutes`** · `genai-host/src/tools/backend.ts:60-66` · function · ×1 files · ×1 uses

```ts
export function withoutSecretRoutes(request: BackendRequest): BackendRequest
```

`request` refusing the routes that answer secret values: a tool gets those through `ToolDeps.secrets`, which checks its role.

<a id="interface-BACKEND_URL"></a>

**`BACKEND_URL`** · `genai-host/src/tools/backend.ts:10` · constant · ×0 files · ×0 uses

```ts
export const BACKEND_URL
```
