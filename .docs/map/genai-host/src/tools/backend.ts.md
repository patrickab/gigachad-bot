# `genai-host/src/tools/backend.ts`

The one authenticated request function by which genai-host calls the Python backend, and the store of typed-in secrets.

The agent tools run in genai-host, but threads, secrets, plugins and workspaces belong to the backend. Each caller names its own route and answer type. The file also receives the opposite direction for one case: secrets the user typed in as a value, which the backend pushes here.

Consumes:
- The backend's /api/internal/tools routes at GIGACHAD_BACKEND_URL, authorised with genai-host's full token

Provides:
- Requests whose refusals carry the backend's HTTP status
- The same request function without the secret routes, which is what tool modules get
- A check that tells a refused connection from other failures
- PUT /tools/secret-values/{requestId}, by which the backend hands over a secret answered by value

Invariants:
- No secret value is logged or put into an error message
- A tool's request is refused by its normalised, decoded path, so another spelling of a secret route does not get through

State:
- Secrets answered by value, by request id, in memory for the process's lifetime

Facts:
- Answer types are the caller's claim: nothing checks the shape of an answer
- The secret-values route checks no token itself: server.ts mounts it behind the full token
- A backend route that answers secret values outside /secrets/ would be open to every tool module

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`deploy/addresses.json`](../../../deploy/addresses.json.md)
- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/engine/threadSetup.ts`](../engine/threadSetup.ts.md)
- [`genai-host/src/gateway/completionBridge.ts`](../gateway/completionBridge.ts.md)
- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/browser.ts`](browser.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/plot.ts`](plot.ts.md)
- [`genai-host/src/tools/plugins.ts`](plugins.ts.md)
- [`genai-host/src/tools/runners.ts`](runners.ts.md)
- [`genai-host/src/tools/schedule.ts`](schedule.ts.md)
- [`genai-host/src/tools/widget.ts`](widget.ts.md)
- [`genai-host/src/tools/workspace.ts`](workspace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BackendError`](#interface-BackendError) | class | ×10 | ×16 | A backend answer other than success; `status` tells the cases of the contract apart, `detail` is the backend's text… | `genai-host/src/tools/backend.ts:28-36` |
| [`threadPath`](#interface-threadPath) | function | ×6 | ×14 | The path of a thread's `route`, e.g. `workspace/review`. | `genai-host/src/tools/backend.ts:81-83` |
| [`BackendRequest`](#interface-BackendRequest) | type | ×5 | ×7 | Calls `path` below `/api/internal/tools` and answers its JSON, undefined for an answer without content. | `genai-host/src/tools/backend.ts:49-53` |
| [`createBackendRequest`](#interface-createBackendRequest) | function | ×3 | ×3 |  | `genai-host/src/tools/backend.ts:55-69` |
| [`SecretValues`](#interface-SecretValues) | class | ×1 | ×2 | Secrets answered by value, pushed by the backend, held in memory by request id. | `genai-host/src/tools/backend.ts:93-113` |
| [`isConnectionRefused`](#interface-isConnectionRefused) | function | ×1 | ×1 | Whether a call failed because nothing listens at the backend's address, as during its restart: it got no request. | `genai-host/src/tools/backend.ts:39-41` |
| [`withoutSecretRoutes`](#interface-withoutSecretRoutes) | function | ×1 | ×1 | `request` refusing the routes that answer secret values: a tool gets those through `ToolDeps.secrets` only, which… | `genai-host/src/tools/backend.ts:72-78` |
| [`BACKEND_URL`](#interface-BACKEND_URL) | constant | ×0 | ×0 |  | `genai-host/src/tools/backend.ts:20` |

<a id="interface-BackendError"></a>

**`BackendError`** · `genai-host/src/tools/backend.ts:28-36` · class · ×10 files · ×16 uses

```ts
export class BackendError extends Error
```

A backend answer other than success; `status` tells the cases of the contract apart, `detail` is the backend's text without the route.

<a id="interface-threadPath"></a>

**`threadPath`** · `genai-host/src/tools/backend.ts:81-83` · function · ×6 files · ×14 uses

```ts
export function threadPath(threadId: string, route: string): string
```

The path of a thread's `route`, e.g. `workspace/review`.

<a id="interface-BackendRequest"></a>

**`BackendRequest`** · `genai-host/src/tools/backend.ts:49-53` · type · ×5 files · ×7 uses

```ts
export type BackendRequest
```

Calls `path` below `/api/internal/tools` and answers its JSON, undefined for an answer without content.

- `Answer` is the caller's word for what the route answers, unchecked
- Any status but success rejects with `BackendError`

<a id="interface-createBackendRequest"></a>

**`createBackendRequest`** · `genai-host/src/tools/backend.ts:55-69` · function · ×3 files · ×3 uses

```ts
export function createBackendRequest(token: string, baseUrl: string = BACKEND_URL): BackendRequest
```

<a id="interface-SecretValues"></a>

**`SecretValues`** · `genai-host/src/tools/backend.ts:93-113` · class · ×1 files · ×2 uses

```ts
export class SecretValues
```

Secrets answered by value, pushed by the backend, held in memory by request id.

<a id="interface-isConnectionRefused"></a>

**`isConnectionRefused`** · `genai-host/src/tools/backend.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function isConnectionRefused(error: unknown): boolean
```

Whether a call failed because nothing listens at the backend's address, as during its restart: it got no request.

<a id="interface-withoutSecretRoutes"></a>

**`withoutSecretRoutes`** · `genai-host/src/tools/backend.ts:72-78` · function · ×1 files · ×1 uses

```ts
export function withoutSecretRoutes(request: BackendRequest): BackendRequest
```

`request` refusing the routes that answer secret values: a tool gets those through `ToolDeps.secrets` only, which checks its role.

<a id="interface-BACKEND_URL"></a>

**`BACKEND_URL`** · `genai-host/src/tools/backend.ts:20` · constant · ×0 files · ×0 uses

```ts
export const BACKEND_URL
```
