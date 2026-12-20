# `pi-host/src/engine/index.ts`

Serves harness-bridge's Engine (the t3 engine) to the backend: one HTTP call route, an image route and an event socket.

The only gigachad code importing harness-bridge. server.ts mounts it behind the full token and the Origin check. Calls and events pass through as JSON; only createSession/importNative are reshaped (role -> agent definition + tool grant), and model fields are replaced while a preview model pin is set.

Consumes:
- harness-bridge Engine (connectT3), GIGACHAD_T3_URL, token file GIGACHAD_T3_TOKEN_FILE
- roleDefinition.ts (role files)
- ToolServer via serveTools (grant issue/bind/revoke)
- PREVIEW_MODEL from ../gateway/previewModel.ts (contract preview-model-pin), the default of createEngineBridge's pinnedModel

Provides:
- POST /engine/call {method, args[]} -> {result}; method must be in CALLABLE_METHOD_NAMES (includes pendingMessages, removeTurn, contextBreakdown)
- GET /engine/images/{imageId}?mime=
- WS /engine/events?session=<id>|all=1&from=<cursor>: every EngineEvent forwarded unfiltered, JSON with Sets as arrays
- connection: lazy Engine proxy for the tool server
- onSessionDeleted(listener): one listener (a later one replaces it) told each session deleteSession deleted

Invariants:
- CALLABLE_METHOD_NAMES is a whitelist typed as keyof Engine: an operation not listed answers 400 invalid_input 'unknown engine method' until added; the types gate fails when the pinned harness-bridge lacks a listed one
- Event relay has no per-type whitelist: a new EngineEvent type (pending.updated) reaches the backend with no change here
- Error body {error:{code,message,capability?,field?,harness?}}; status by code (unsupported 409, conflict 409, not_found 404, unavailable 503)
- Only `send` has argument decoding (base64 image -> bytes); other args pass as JSON
- The deletion listener runs only after deleteSession succeeded and the tool token was revoked
- With a pinned model: every createSession, every setModel naming a model and every imported thread reach the engine on the pinned model; harness and thinking unchanged; a thinking-only setModel passes as is
- Without a pin (pinnedModel undefined) models pass exactly as requested or as the role's defaults give them

Facts:
- deleteSession also revokes the thread's tool token
- Engine reconnects lazily after an `unavailable` failure
- Forks and turns on threads started elsewhere are not pinned

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/auth.ts`](../auth.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`pi-host/src/gateway/previewModel.ts`](../gateway/previewModel.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:68` |
| [`EngineBridge`](#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:78-94` |
| [`EngineSocketData`](#interface-EngineSocketData) | type | ×1 | ×3 | The data of one `/engine/events` socket; `stop` ends its engine iteration. | `pi-host/src/engine/index.ts:74` |
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 | A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read… | `pi-host/src/engine/index.ts:111-321` |
| [`connectEngine`](#interface-connectEngine) | function | ×0 | ×0 | Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used. | `pi-host/src/engine/index.ts:97-105` |
| [`lastSessionModel`](#interface-lastSessionModel) | function | ×0 | ×0 | The last `provider/model` and thinking level a Pi session file switched to. | `pi-host/src/engine/index.ts:382-400` |

<a id="interface-EVENTS_PATH"></a>

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:68` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

<a id="interface-EngineBridge"></a>

**`EngineBridge`** · `pi-host/src/engine/index.ts:78-94` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

<a id="interface-EngineSocketData"></a>

**`EngineSocketData`** · `pi-host/src/engine/index.ts:74` · type · ×1 files · ×3 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `stop` ends its engine iteration.

<a id="interface-createEngineBridge"></a>

**`createEngineBridge`** · `pi-host/src/engine/index.ts:111-321` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge(
  connect: () => Promise<Engine> = connectEngine,
  rolesDirectory = ROLES_DIRECTORY,
  pinnedModel: string | undefined = PREVIEW_MODEL,
): EngineBridge
```

A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read
from `rolesDirectory`; `pinnedModel` replaces the model of every thread start and model change.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `pi-host/src/engine/index.ts:97-105` · function · ×0 files · ×0 uses

```ts
export async function connectEngine(): Promise<Engine>
```

Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used.

<a id="interface-lastSessionModel"></a>

**`lastSessionModel`** · `pi-host/src/engine/index.ts:382-400` · function · ×0 files · ×0 uses

```ts
export async function lastSessionModel(path: string): Promise<{ model?: string; thinking?: string }>
```

The last `provider/model` and thinking level a Pi session file switched to.
