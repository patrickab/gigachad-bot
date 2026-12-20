# `pi-host/src/tools/backend.ts`

pi-host's side of the backend's secrets and UI-only parts (contract gigachad-tool-server, "Backend internal API for…

## Directory

- [`pi-host/src/tools/`](../tools.md)

## Imports

- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/tools/host.ts`](host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BackendClient`](#interface-BackendClient) | type | ×1 | ×2 |  | `pi-host/src/tools/backend.ts:36-44` |
| [`BackendError`](#interface-BackendError) | class | ×1 | ×4 | A backend answer other than success; `status` tells the cases of the contract apart. | `pi-host/src/tools/backend.ts:22-29` |
| [`SecretValues`](#interface-SecretValues) | class | ×1 | ×2 | Secrets answered by value, pushed by the backend, held in memory by request id. | `pi-host/src/tools/backend.ts:85-105` |
| [`ThreadUiPart`](#interface-ThreadUiPart) | type | ×1 | ×1 | A UI-only part of a thread as the backend stores it (the kit's `UiOnlyPart`). | `pi-host/src/tools/backend.ts:34` |
| [`createBackendClient`](#interface-createBackendClient) | function | ×1 | ×1 |  | `pi-host/src/tools/backend.ts:46-75` |
| [`BACKEND_URL`](#interface-BACKEND_URL) | constant | ×0 | ×0 |  | `pi-host/src/tools/backend.ts:16` |
| [`SecretRequestOutcome`](#interface-SecretRequestOutcome) | type | ×0 | ×0 |  | `pi-host/src/tools/backend.ts:31` |

<a id="interface-BackendClient"></a>

**`BackendClient`** · `pi-host/src/tools/backend.ts:36-44` · type · ×1 files · ×2 uses

```ts
export type BackendClient
```

<a id="interface-BackendError"></a>

**`BackendError`** · `pi-host/src/tools/backend.ts:22-29` · class · ×1 files · ×4 uses

```ts
export class BackendError extends Error
```

A backend answer other than success; `status` tells the cases of the contract apart.

<a id="interface-SecretValues"></a>

**`SecretValues`** · `pi-host/src/tools/backend.ts:85-105` · class · ×1 files · ×2 uses

```ts
export class SecretValues
```

Secrets answered by value, pushed by the backend, held in memory by request id.

<a id="interface-ThreadUiPart"></a>

**`ThreadUiPart`** · `pi-host/src/tools/backend.ts:34` · type · ×1 files · ×1 uses

```ts
export type ThreadUiPart
```

A UI-only part of a thread as the backend stores it (the kit's `UiOnlyPart`).

<a id="interface-createBackendClient"></a>

**`createBackendClient`** · `pi-host/src/tools/backend.ts:46-75` · function · ×1 files · ×1 uses

```ts
export function createBackendClient(token: string, baseUrl: string = BACKEND_URL): BackendClient
```

<a id="interface-BACKEND_URL"></a>

**`BACKEND_URL`** · `pi-host/src/tools/backend.ts:16` · constant · ×0 files · ×0 uses

```ts
export const BACKEND_URL
```

<a id="interface-SecretRequestOutcome"></a>

**`SecretRequestOutcome`** · `pi-host/src/tools/backend.ts:31` · type · ×0 files · ×0 uses

```ts
export type SecretRequestOutcome
```
