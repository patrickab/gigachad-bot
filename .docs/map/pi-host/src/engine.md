# `pi-host/src/engine`

Serves the Pi engine, with moved and frozen threads, to the backend and turns a thread's place into its setup.

The engine bridge exposes harness-bridge's Engine over HTTP and a websocket; a client resuming the event socket sends its cursor in a first frame rather than the URL, so long threads stay within request-line limits. Behind it stands the Pi engine wrapped so every thread the app ever showed keeps its id: the threads store in pi-host's own state dir holds moved threads (old ids kept as aliases of Pi sessions) and frozen threads (read-only listings, transcripts and images), read by the engine; the one-time move that wrote it has been run and removed. A thread's place (global place file, its role file, the project place file committed in its repository, its deviations stored by the backend) is resolved by harness-bridge; this folder completes the definition with one tool grant per tool server the place names (pi-host's gigachad server, agent-factory's) and hands it to the engine only through createSession or setAgent, keeping the grants it needs to reuse itself. Before a call that may start a role thread's agent process, the turn-start refresh resolves the place again and applies it only when its config version changed, so existing threads follow committed changes from their next turn. A preview's pi-host shares the machine's Pi engine with the running app, so with the own-threads switch set the bridge lets it change only the threads it created itself.

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`factoryGrants.ts`](engine/factoryGrants.ts.md)   | Issues, binds and revokes threads' grants on agent-factory's tool server via the factory CLI, recording bound grants. |
| [`index.ts`](engine/index.ts.md)                   | Serves harness-bridge's Engine (by default the Pi engine with moved and frozen threads) over HTTP and an event socket. |
| [`ownThreads.ts`](engine/ownThreads.ts.md)         | Own threads (contract own-threads): a preview's pi-host shares the machine's Pi engine, so its thread ids are the… |
| [`piService.ts`](engine/piService.ts.md)           | Keeper of the Pi engine service: run by run-pi-engine.sh as the main process of gigachad-bot-pi-engine.service (or of… |
| [`piThreads.ts`](engine/piThreads.ts.md)           | The Engine pi-host serves: the Pi engine plus the threads store's moved threads (old ids) and frozen read-only threads. |
| [`roleDefinition.ts`](engine/roleDefinition.ts.md) | Resolves a role thread's place through harness-bridge and completes its agent definition and tool grants. |
| [`threadSetup.ts`](engine/threadSetup.ts.md)       | Turn-start refresh: re-resolves a role thread's place before each turn and applies it when its config version changed. |
| [`threadsStore.ts`](engine/threadsStore.ts.md)     | The store of what the retired engine leaves behind for pi-host: moved threads (an old thread id kept as an alias of the… |

## Imports from

- [`pi-host/src/`](../src.md)
- [`pi-host/src/gateway/`](gateway.md)
- [`pi-host/src/tools/`](tools.md)

## Imported by

- [`pi-host/src/`](../src.md)
- [`pi-host/src/tools/`](tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EVENTS_PATH`](engine/index.ts.md#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:114` |
| [`EngineBridge`](engine/index.ts.md#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:129-148` |
| [`EngineSocketData`](engine/index.ts.md#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `pi-host/src/engine/index.ts:123-125` |
| [`FACTORY_GRANTS_FILE`](engine/factoryGrants.ts.md#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir. | `pi-host/src/engine/factoryGrants.ts:36` |
| [`ROLES_DIRECTORY`](engine/roleDefinition.ts.md#interface-ROLES_DIRECTORY) | constant | ×1 | ×1 | The repository's `roles/` folder. | `pi-host/src/engine/roleDefinition.ts:47` |
| [`ThreadConfig`](engine/roleDefinition.ts.md#interface-ThreadConfig) | type | ×1 | ×1 | A thread's record in the backend: its role name and deviations. | `pi-host/src/engine/roleDefinition.ts:67` |
| [`ThreadRecords`](engine/threadSetup.ts.md#interface-ThreadRecords) | type | ×1 | ×1 | The backend's thread records (contract thread-config, internal routes). | `pi-host/src/engine/threadSetup.ts:45-52` |
| [`callFactoryCli`](engine/factoryGrants.ts.md#interface-callFactoryCli) | function | ×1 | ×1 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `pi-host/src/engine/factoryGrants.ts:147-172` |
| [`configVersionStore`](engine/threadSetup.ts.md#interface-configVersionStore) | function | ×1 | ×1 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `pi-host/src/engine/threadSetup.ts:236-252` |
| [`createEngineBridge`](engine/index.ts.md#interface-createEngineBridge) | function | ×1 | ×2 |  | `pi-host/src/engine/index.ts:174-460` |
| [`createFactoryGrants`](engine/factoryGrants.ts.md#interface-createFactoryGrants) | function | ×1 | ×1 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `pi-host/src/engine/factoryGrants.ts:69-109` |

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:114` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

**`EngineBridge`** · `pi-host/src/engine/index.ts:129-148` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

**`EngineSocketData`** · `pi-host/src/engine/index.ts:123-125` · type · ×1 files · ×4 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration.

**`FACTORY_GRANTS_FILE`** · `pi-host/src/engine/factoryGrants.ts:36` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir.

**`ROLES_DIRECTORY`** · `pi-host/src/engine/roleDefinition.ts:47` · constant · ×1 files · ×1 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

**`ThreadConfig`** · `pi-host/src/engine/roleDefinition.ts:67` · type · ×1 files · ×1 uses

```ts
export type ThreadConfig
```

A thread's record in the backend: its role name and deviations.

**`ThreadRecords`** · `pi-host/src/engine/threadSetup.ts:45-52` · type · ×1 files · ×1 uses

```ts
export type ThreadRecords
```

The backend's thread records (contract thread-config, internal routes).

**`callFactoryCli`** · `pi-host/src/engine/factoryGrants.ts:147-172` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.

**`configVersionStore`** · `pi-host/src/engine/threadSetup.ts:236-252` · function · ×1 files · ×1 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

**`createEngineBridge`** · `pi-host/src/engine/index.ts:174-460` · function · ×1 files · ×2 uses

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

**`createFactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:69-109` · function · ×1 files · ×1 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).
