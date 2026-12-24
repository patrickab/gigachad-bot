# `genai-host/src/engine`

?

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`factoryGrants.ts`](engine/factoryGrants.ts.md)   | Threads' grants on agent-factory's tool server (contract thread-supervisor, sections 1 and 3), held through the… |
| [`index.ts`](engine/index.ts.md)                   | Engine bridge: serves harness-bridge's `Engine` to the backend over HTTP and WS. |
| [`ownThreads.ts`](engine/ownThreads.ts.md)         | Own threads (contract own-threads): a preview's genai-host shares the machine's Pi engine, so its thread ids are the… |
| [`piService.ts`](engine/piService.ts.md)           | Keeper of the Pi engine service: run by run-pi-engine.sh as the main process of gigachad-bot-pi-engine.service (or of… |
| [`piThreads.ts`](engine/piThreads.ts.md)           | The Engine genai-host serves (contracts pi-only-engine, threads-store "What genai-host's engine serves from it"):… |
| [`roleDefinition.ts`](engine/roleDefinition.ts.md) | A role thread's place (contract thread-config, contract places): resolved by harness-bridge's `resolvePlace` from the… |
| [`threadSetup.ts`](engine/threadSetup.ts.md)       | Turn-start refresh (contract thread-config): before an engine call that can start a role thread's agent process, the… |
| [`threadsStore.ts`](engine/threadsStore.ts.md)     | The store of what the retired engine leaves behind for genai-host: moved threads (an old thread id kept as an alias of… |

## Imports from

- [`genai-host/src/`](../src.md)
- [`genai-host/src/gateway/`](gateway.md)
- [`genai-host/src/tools/`](tools.md)

## Imported by

- [`genai-host/src/`](../src.md)
- [`genai-host/src/tools/`](tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](engine/index.ts.md#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:114` |
| [`EngineBridge`](engine/index.ts.md#interface-EngineBridge) | type | ×1 | ×1 |  | `genai-host/src/engine/index.ts:129-148` |
| [`EngineSocketData`](engine/index.ts.md#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `genai-host/src/engine/index.ts:123-125` |
| [`FACTORY_GRANTS_FILE`](engine/factoryGrants.ts.md#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir. | `genai-host/src/engine/factoryGrants.ts:36` |
| [`ROLES_DIRECTORY`](engine/roleDefinition.ts.md#interface-ROLES_DIRECTORY) | constant | ×1 | ×1 | The repository's `roles/` folder. | `genai-host/src/engine/roleDefinition.ts:47` |
| [`ThreadConfig`](engine/roleDefinition.ts.md#interface-ThreadConfig) | type | ×1 | ×1 | A thread's record in the backend: its role name and deviations. | `genai-host/src/engine/roleDefinition.ts:67` |
| [`ThreadRecords`](engine/threadSetup.ts.md#interface-ThreadRecords) | type | ×1 | ×1 | The backend's thread records (contract thread-config, internal routes). | `genai-host/src/engine/threadSetup.ts:45-52` |
| [`callFactoryCli`](engine/factoryGrants.ts.md#interface-callFactoryCli) | function | ×1 | ×1 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `genai-host/src/engine/factoryGrants.ts:147-172` |
| [`configVersionStore`](engine/threadSetup.ts.md#interface-configVersionStore) | function | ×1 | ×1 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `genai-host/src/engine/threadSetup.ts:236-252` |
| [`createEngineBridge`](engine/index.ts.md#interface-createEngineBridge) | function | ×1 | ×2 |  | `genai-host/src/engine/index.ts:174-460` |
| [`createFactoryGrants`](engine/factoryGrants.ts.md#interface-createFactoryGrants) | function | ×1 | ×1 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `genai-host/src/engine/factoryGrants.ts:69-109` |

**`EVENTS_PATH`** · `genai-host/src/engine/index.ts:114` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

**`EngineBridge`** · `genai-host/src/engine/index.ts:129-148` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

**`EngineSocketData`** · `genai-host/src/engine/index.ts:123-125` · type · ×1 files · ×4 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration.

**`FACTORY_GRANTS_FILE`** · `genai-host/src/engine/factoryGrants.ts:36` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir.

**`ROLES_DIRECTORY`** · `genai-host/src/engine/roleDefinition.ts:47` · constant · ×1 files · ×1 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

**`ThreadConfig`** · `genai-host/src/engine/roleDefinition.ts:67` · type · ×1 files · ×1 uses

```ts
export type ThreadConfig
```

A thread's record in the backend: its role name and deviations.

**`ThreadRecords`** · `genai-host/src/engine/threadSetup.ts:45-52` · type · ×1 files · ×1 uses

```ts
export type ThreadRecords
```

The backend's thread records (contract thread-config, internal routes).

**`callFactoryCli`** · `genai-host/src/engine/factoryGrants.ts:147-172` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.

**`configVersionStore`** · `genai-host/src/engine/threadSetup.ts:236-252` · function · ×1 files · ×1 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

**`createEngineBridge`** · `genai-host/src/engine/index.ts:174-460` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge({
  connect = connectPiThreads,
  rolesDirectory = ROLES_DIRECTORY,
  globalPlaceFile,
  pinnedModel = PREVIEW_MODEL,
  factoryGrants = createFactoryGrants(),
  configVersions = configVersionStore(),
  ownThreadsFile = process.env.GIGACHAD_OWN_THREADS_FILE,
  skillLibrary,
}: EngineBridgeOptions = {}): EngineBridge
```

**`createFactoryGrants`** · `genai-host/src/engine/factoryGrants.ts:69-109` · function · ×1 files · ×1 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).
