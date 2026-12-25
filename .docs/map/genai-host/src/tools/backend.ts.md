# `genai-host/src/tools/backend.ts`

Client through which genai-host's agent tools reach the Python backend: secrets, widgets, plugins, merges, threads.

The agent tools run in genai-host, but threads, secrets, plugins and workspaces belong to the backend. This client is the way there. It also receives the opposite direction for one case: secrets the user typed in as a value, which the backend pushes here and which are kept in memory only.

Consumes:
- The backend's /api/internal/tools routes at GIGACHAD_BACKEND_URL (default http://127.0.0.1:8001), authorised with genai-host's full token

Provides:
- Typed calls whose refusals carry the backend's HTTP status, so callers can tell the cases apart; an unreachable backend or a timeout throws an error without one
- A check that tells a refused connection from other failures; the client itself repeats nothing, the tool host repeats its publishes
- PUT /tools/secret-values/{requestId}, by which the backend hands over a secret answered by value
- Thread config lookup and creation for the engine bridge's refresh at turn start
- Starting a workspace's review, asking for its merge without review, holding a merge still to come and lifting that hold
- Requesting a worktree for a thread that only reads the main checkout

Invariants:
- No secret value is logged or put into an error message
- A held secret is given out only for the thread it was answered in

State:
- Secrets answered by value, by request id, in memory for the process's lifetime: a restart loses them

Facts:
- A 404 means `none` for a widget or a thread config, and a 409 on creating a config means it already exists; neither is thrown
- Only the check whether a project has plugins has a timeout of its own (3 s), because the start and the turns of threads whose role lists the plugin tools wait for it
- The secret-values route checks no token itself: server.ts mounts it behind the full token

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`deploy/addresses.json`](../../../deploy/addresses.json.md)
- [`genai-host/src/engine/roleDefinition.ts`](../engine/roleDefinition.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](../engine/threadSetup.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/browser.ts`](browser.ts.md)
- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/plugins.ts`](plugins.ts.md)
- [`genai-host/src/tools/runners.ts`](runners.ts.md)
- [`genai-host/src/tools/workspace.ts`](workspace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BackendError`](#interface-BackendError) | class | ×5 | ×8 | A backend answer other than success; `status` tells the cases of the contract apart. | `genai-host/src/tools/backend.ts:33-40` |
| [`createBackendClient`](#interface-createBackendClient) | function | ×2 | ×2 |  | `genai-host/src/tools/backend.ts:78-172` |
| [`BackendClient`](#interface-BackendClient) | type | ×1 | ×3 |  | `genai-host/src/tools/backend.ts:55-76` |
| [`SecretValues`](#interface-SecretValues) | class | ×1 | ×2 | Secrets answered by value, pushed by the backend, held in memory by request id. | `genai-host/src/tools/backend.ts:182-202` |
| [`ThreadUiPart`](#interface-ThreadUiPart) | type | ×1 | ×1 | A UI-only part of a thread as the backend stores it (the kit's `UiOnlyPart`). | `genai-host/src/tools/backend.ts:50` |
| [`isConnectionRefused`](#interface-isConnectionRefused) | function | ×1 | ×1 | Whether a call failed because nothing listens at the backend's address, as during its restart: it got no request. | `genai-host/src/tools/backend.ts:43-45` |
| [`BACKEND_URL`](#interface-BACKEND_URL) | constant | ×0 | ×0 |  | `genai-host/src/tools/backend.ts:23` |
| [`SecretRequestOutcome`](#interface-SecretRequestOutcome) | type | ×0 | ×0 |  | `genai-host/src/tools/backend.ts:47` |
| [`ThreadItem`](#interface-ThreadItem) | type | ×0 | ×0 | A status line or notice a tool set or raised in a thread (the kit's `ThreadItemPart` without its session). | `genai-host/src/tools/backend.ts:53` |

<a id="interface-BackendError"></a>

**`BackendError`** · `genai-host/src/tools/backend.ts:33-40` · class · ×5 files · ×8 uses

```ts
export class BackendError extends Error
```

A backend answer other than success; `status` tells the cases of the contract apart.

<a id="interface-createBackendClient"></a>

**`createBackendClient`** · `genai-host/src/tools/backend.ts:78-172` · function · ×2 files · ×2 uses

```ts
export function createBackendClient(token: string, baseUrl: string = BACKEND_URL): BackendClient
```

<a id="interface-BackendClient"></a>

**`BackendClient`** · `genai-host/src/tools/backend.ts:55-76` · type · ×1 files · ×3 uses

```ts
export type BackendClient
```

<a id="interface-SecretValues"></a>

**`SecretValues`** · `genai-host/src/tools/backend.ts:182-202` · class · ×1 files · ×2 uses

```ts
export class SecretValues
```

Secrets answered by value, pushed by the backend, held in memory by request id.

<a id="interface-ThreadUiPart"></a>

**`ThreadUiPart`** · `genai-host/src/tools/backend.ts:50` · type · ×1 files · ×1 uses

```ts
export type ThreadUiPart
```

A UI-only part of a thread as the backend stores it (the kit's `UiOnlyPart`).

<a id="interface-isConnectionRefused"></a>

**`isConnectionRefused`** · `genai-host/src/tools/backend.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function isConnectionRefused(error: unknown): boolean
```

Whether a call failed because nothing listens at the backend's address, as during its restart: it got no request.

<a id="interface-BACKEND_URL"></a>

**`BACKEND_URL`** · `genai-host/src/tools/backend.ts:23` · constant · ×0 files · ×0 uses

```ts
export const BACKEND_URL
```

<a id="interface-SecretRequestOutcome"></a>

**`SecretRequestOutcome`** · `genai-host/src/tools/backend.ts:47` · type · ×0 files · ×0 uses

```ts
export type SecretRequestOutcome
```

<a id="interface-ThreadItem"></a>

**`ThreadItem`** · `genai-host/src/tools/backend.ts:53` · type · ×0 files · ×0 uses

```ts
export type ThreadItem
```

A status line or notice a tool set or raised in a thread (the kit's `ThreadItemPart` without its session).
