# `pi-host/src/engine/index.ts`

Engine bridge: serves harness-bridge's `Engine` (the t3 engine) to the backend over HTTP and WS.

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
| [`EVENTS_PATH`](#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:59` |
| [`EngineBridge`](#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:69-83` |
| [`EngineSocketData`](#interface-EngineSocketData) | type | ×1 | ×2 | The data of one `/engine/events` socket; `stop` ends its engine iteration. | `pi-host/src/engine/index.ts:65` |
| [`createEngineBridge`](#interface-createEngineBridge) | function | ×1 | ×2 | A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read… | `pi-host/src/engine/index.ts:100-281` |
| [`connectEngine`](#interface-connectEngine) | function | ×0 | ×0 | Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used. | `pi-host/src/engine/index.ts:86-94` |
| [`lastSessionModel`](#interface-lastSessionModel) | function | ×0 | ×0 | The last `provider/model` and thinking level a Pi session file switched to. | `pi-host/src/engine/index.ts:342-360` |

<a id="interface-EVENTS_PATH"></a>

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:59` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

<a id="interface-EngineBridge"></a>

**`EngineBridge`** · `pi-host/src/engine/index.ts:69-83` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

<a id="interface-EngineSocketData"></a>

**`EngineSocketData`** · `pi-host/src/engine/index.ts:65` · type · ×1 files · ×2 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `stop` ends its engine iteration.

<a id="interface-createEngineBridge"></a>

**`createEngineBridge`** · `pi-host/src/engine/index.ts:100-281` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge(connect: () => Promise<Engine> = connectEngine, rolesDirectory = ROLES_DIRECTORY): EngineBridge
```

A bridge over `connect`, called lazily on first use and again after the engine failed `unavailable`; roles are read
from `rolesDirectory`.

<a id="interface-connectEngine"></a>

**`connectEngine`** · `pi-host/src/engine/index.ts:86-94` · function · ×0 files · ×0 uses

```ts
export async function connectEngine(): Promise<Engine>
```

Connect to the t3 engine of the contract, reading the token file on each connect so a re-issued token is used.

<a id="interface-lastSessionModel"></a>

**`lastSessionModel`** · `pi-host/src/engine/index.ts:342-360` · function · ×0 files · ×0 uses

```ts
export async function lastSessionModel(path: string): Promise<{ model?: string; thinking?: string }>
```

The last `provider/model` and thinking level a Pi session file switched to.
