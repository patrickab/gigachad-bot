# `pi-host/src/engine/index.ts`

Serves harness-bridge's Engine (the t3 engine) to the backend: one HTTP call route, an image route and an event socket.

The only gigachad code importing harness-bridge. server.ts mounts it behind the full token and the Origin check. Calls and events pass through as JSON; only createSession/importNative are reshaped (role -> agent definition + tool grant).

Consumes:
- harness-bridge Engine (connectT3), GIGACHAD_T3_URL, token file GIGACHAD_T3_TOKEN_FILE
- roleDefinition.ts (role files)
- ToolServer via serveTools (grant issue/bind/revoke)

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

Facts:
- deleteSession also revokes the thread's tool token
- Engine reconnects lazily after an `unavailable` failure

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/auth.ts`](../auth.ts.md)
- [`pi-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:63` |
| [`EngineBridge`](#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:73-89` |
| [`EngineSocketData`](#interface-EngineSocketData) | type | ×1 | ×3 | The data of one `/engine/events` socket; `stop` ends its engine iteration. | `pi-host/src/engine/index.ts:69` |
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 | A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read… | `pi-host/src/engine/index.ts:106-295` |
| [`connectEngine`](#interface-connectEngine) | function | ×0 | ×0 | Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used. | `pi-host/src/engine/index.ts:92-100` |
| [`lastSessionModel`](#interface-lastSessionModel) | function | ×0 | ×0 | The last `provider/model` and thinking level a Pi session file switched to. | `pi-host/src/engine/index.ts:356-374` |

<a id="interface-EVENTS_PATH"></a>

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:63` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

<a id="interface-EngineBridge"></a>

**`EngineBridge`** · `pi-host/src/engine/index.ts:73-89` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

<a id="interface-EngineSocketData"></a>

**`EngineSocketData`** · `pi-host/src/engine/index.ts:69` · type · ×1 files · ×3 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `stop` ends its engine iteration.

<a id="interface-createEngineBridge"></a>

**`createEngineBridge`** · `pi-host/src/engine/index.ts:106-295` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge(connect: () => Promise<Engine> = connectEngine, rolesDirectory = ROLES_DIRECTORY): EngineBridge
```

A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read
from `rolesDirectory`.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `pi-host/src/engine/index.ts:92-100` · function · ×0 files · ×0 uses

```ts
export async function connectEngine(): Promise<Engine>
```

Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used.

<a id="interface-lastSessionModel"></a>

**`lastSessionModel`** · `pi-host/src/engine/index.ts:356-374` · function · ×0 files · ×0 uses

```ts
export async function lastSessionModel(path: string): Promise<{ model?: string; thinking?: string }>
```

The last `provider/model` and thinking level a Pi session file switched to.
