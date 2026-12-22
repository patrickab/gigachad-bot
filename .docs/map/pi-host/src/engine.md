# `pi-host/src/engine`

Serves the t3 agent engine to the backend and turns role files into thread definitions and tool grants.

The engine bridge exposes harness-bridge's Engine over HTTP and a websocket; a client resuming the event socket sends its cursor in a first frame rather than the URL, so long threads stay within request-line limits. When a thread is created or imported with a role, the role builder reads the role file into an agent definition and one tool grant per tool server the role names (pi-host's gigachad server, agent-factory's); harness-bridge translates and stores the definition in the t3 fork. Before a call that may start a role thread's agent process, the setup refresh rebuilds that thread's definition from its role's current file and stores it in the fork when it differs, so existing threads follow role changes from their next process start.

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`factoryGrants.ts`](engine/factoryGrants.ts.md)   | Issues, binds and revokes threads' grants on agent-factory's tool server via the factory CLI, recording bound grants. |
| [`forkDefinition.ts`](engine/forkDefinition.ts.md) | A thread's agent definition as the t3 fork stores it: harness-bridge's translation of an `AgentDefinition` into the… |
| [`index.ts`](engine/index.ts.md)                   | Serves harness-bridge's Engine (the t3 engine) to the backend: one HTTP call route, an image route and an event socket. |
| [`roleDefinition.ts`](engine/roleDefinition.ts.md) | Builds an agent definition from a role file: with fresh tool grants for a new thread, without them for an existing one. |
| [`threadSetup.ts`](engine/threadSetup.ts.md)       | Thread setup refresh: before an engine call that can start a role thread's agent process, the thread's stored agent… |

## Imports from

- [`pi-host/src/`](../src.md)
- [`pi-host/src/gateway/`](gateway.md)

## Imported by

- [`pi-host/src/`](../src.md)
- [`pi-host/src/tools/`](tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](engine/index.ts.md#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:94` |
| [`EngineBridge`](engine/index.ts.md#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:109-128` |
| [`EngineSocketData`](engine/index.ts.md#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `pi-host/src/engine/index.ts:103-105` |
| [`FACTORY_GRANTS_FILE`](engine/factoryGrants.ts.md#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir. | `pi-host/src/engine/factoryGrants.ts:32` |
| [`ROLES_DIRECTORY`](engine/roleDefinition.ts.md#interface-ROLES_DIRECTORY) | constant | ×1 | ×1 | The repository's `roles/` folder. | `pi-host/src/engine/roleDefinition.ts:37` |
| [`callFactoryCli`](engine/factoryGrants.ts.md#interface-callFactoryCli) | function | ×1 | ×1 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `pi-host/src/engine/factoryGrants.ts:156-181` |
| [`createEngineBridge`](engine/index.ts.md#interface-createEngineBridge) | function | ×1 | ×2 |  | `pi-host/src/engine/index.ts:155-407` |
| [`createFactoryGrants`](engine/factoryGrants.ts.md#interface-createFactoryGrants) | function | ×1 | ×1 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `pi-host/src/engine/factoryGrants.ts:59-93` |

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:94` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

**`EngineBridge`** · `pi-host/src/engine/index.ts:109-128` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

**`EngineSocketData`** · `pi-host/src/engine/index.ts:103-105` · type · ×1 files · ×4 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration.

**`FACTORY_GRANTS_FILE`** · `pi-host/src/engine/factoryGrants.ts:32` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir.

**`ROLES_DIRECTORY`** · `pi-host/src/engine/roleDefinition.ts:37` · constant · ×1 files · ×1 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

**`callFactoryCli`** · `pi-host/src/engine/factoryGrants.ts:156-181` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.

**`createEngineBridge`** · `pi-host/src/engine/index.ts:155-407` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge({
  connect = connectEngine,
  rolesDirectory = ROLES_DIRECTORY,
  pinnedModel = PREVIEW_MODEL,
  factoryGrants = createFactoryGrants(),
}: EngineBridgeOptions = {}): EngineBridge
```

**`createFactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:59-93` · function · ×1 files · ×1 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).
