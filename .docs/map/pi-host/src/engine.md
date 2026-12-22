# `pi-host/src/engine`

Serves the t3 agent engine to the backend and turns a thread's resolved place into its definition and tool grants.

The engine bridge exposes harness-bridge's Engine over HTTP and a websocket; a client resuming the event socket sends its cursor in a first frame rather than the URL, so long threads stay within request-line limits. A thread's place (global place file, its role file, the project place file committed in its repository, its deviations stored by the backend) is resolved by harness-bridge; this folder completes the definition with one tool grant per tool server the place names (pi-host's gigachad server, agent-factory's) and stores it in the t3 fork. Before a call that may start a role thread's agent process, the turn-start refresh resolves the place again and applies it only when its config version changed, so existing threads follow committed changes from their next turn.

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`factoryGrants.ts`](engine/factoryGrants.ts.md)   | Issues, binds and revokes threads' grants on agent-factory's tool server via the factory CLI, recording bound grants. |
| [`forkDefinition.ts`](engine/forkDefinition.ts.md) | Translates an agent definition into the t3 fork's stored body and reads/writes its per-thread definition store. |
| [`index.ts`](engine/index.ts.md)                   | Serves harness-bridge's Engine (the t3 engine) to the backend: call, resolve and image routes and an event socket. |
| [`roleDefinition.ts`](engine/roleDefinition.ts.md) | Resolves a role thread's place through harness-bridge and completes its agent definition and tool grants. |
| [`threadSetup.ts`](engine/threadSetup.ts.md)       | Turn-start refresh: re-resolves a role thread's place before each turn and applies it when its config version changed. |

## Imports from

- [`pi-host/src/`](../src.md)
- [`pi-host/src/gateway/`](gateway.md)

## Imported by

- [`pi-host/src/`](../src.md)
- [`pi-host/src/tools/`](tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](engine/index.ts.md#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:110` |
| [`EngineBridge`](engine/index.ts.md#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:125-145` |
| [`EngineSocketData`](engine/index.ts.md#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `pi-host/src/engine/index.ts:119-121` |
| [`FACTORY_GRANTS_FILE`](engine/factoryGrants.ts.md#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir. | `pi-host/src/engine/factoryGrants.ts:33` |
| [`ROLES_DIRECTORY`](engine/roleDefinition.ts.md#interface-ROLES_DIRECTORY) | constant | ×1 | ×1 | The repository's `roles/` folder. | `pi-host/src/engine/roleDefinition.ts:44` |
| [`ThreadConfig`](engine/roleDefinition.ts.md#interface-ThreadConfig) | type | ×1 | ×1 | A thread's record in the backend: its role name and deviations. | `pi-host/src/engine/roleDefinition.ts:57` |
| [`ThreadRecords`](engine/threadSetup.ts.md#interface-ThreadRecords) | type | ×1 | ×1 | The backend's thread records (contract thread-config, internal routes). | `pi-host/src/engine/threadSetup.ts:42-47` |
| [`callFactoryCli`](engine/factoryGrants.ts.md#interface-callFactoryCli) | function | ×1 | ×1 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `pi-host/src/engine/factoryGrants.ts:158-183` |
| [`configVersionStore`](engine/threadSetup.ts.md#interface-configVersionStore) | function | ×1 | ×1 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `pi-host/src/engine/threadSetup.ts:220-240` |
| [`createEngineBridge`](engine/index.ts.md#interface-createEngineBridge) | function | ×1 | ×2 |  | `pi-host/src/engine/index.ts:175-495` |
| [`createFactoryGrants`](engine/factoryGrants.ts.md#interface-createFactoryGrants) | function | ×1 | ×1 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `pi-host/src/engine/factoryGrants.ts:60-94` |

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:110` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

**`EngineBridge`** · `pi-host/src/engine/index.ts:125-145` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

**`EngineSocketData`** · `pi-host/src/engine/index.ts:119-121` · type · ×1 files · ×4 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration.

**`FACTORY_GRANTS_FILE`** · `pi-host/src/engine/factoryGrants.ts:33` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir.

**`ROLES_DIRECTORY`** · `pi-host/src/engine/roleDefinition.ts:44` · constant · ×1 files · ×1 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

**`ThreadConfig`** · `pi-host/src/engine/roleDefinition.ts:57` · type · ×1 files · ×1 uses

```ts
export type ThreadConfig
```

A thread's record in the backend: its role name and deviations.

**`ThreadRecords`** · `pi-host/src/engine/threadSetup.ts:42-47` · type · ×1 files · ×1 uses

```ts
export type ThreadRecords
```

The backend's thread records (contract thread-config, internal routes).

**`callFactoryCli`** · `pi-host/src/engine/factoryGrants.ts:158-183` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.

**`configVersionStore`** · `pi-host/src/engine/threadSetup.ts:220-240` · function · ×1 files · ×1 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

**`createEngineBridge`** · `pi-host/src/engine/index.ts:175-495` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge({
  connect = connectEngine,
  rolesDirectory = ROLES_DIRECTORY,
  globalPlaceFile,
  pinnedModel = PREVIEW_MODEL,
  factoryGrants = createFactoryGrants(),
  configVersions = configVersionStore(),
}: EngineBridgeOptions = {}): EngineBridge
```

**`createFactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:60-94` · function · ×1 files · ×1 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).
