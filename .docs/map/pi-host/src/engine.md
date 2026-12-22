# `pi-host/src/engine`

Serves the chosen agent engine (t3, or Pi composed with t3) to the backend and turns a thread's place into its setup.

The engine bridge exposes harness-bridge's Engine over HTTP and a websocket; a client resuming the event socket sends its cursor in a first frame rather than the URL, so long threads stay within request-line limits. Which engine stands behind it is chosen once at start from GIGACHAD_ENGINE: t3, or the Pi engine composed with the read-only t3 connection so every thread keeps its id after a switch (t3 threads Pi continues are served by Pi under their t3 id, others stay readable from t3). A thread's place (global place file, its role file, the project place file committed in its repository, its deviations stored by the backend) is resolved by harness-bridge; this folder completes the definition with one tool grant per tool server the place names (pi-host's gigachad server, agent-factory's) and hands it to the engine only through createSession or setAgent, keeping the grants it needs to reuse itself. Before a call that may start a role thread's agent process, the turn-start refresh resolves the place again and applies it only when its config version changed, kept per engine, so existing threads follow committed changes from their next turn.

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`engineChoice.ts`](engine/engineChoice.ts.md)     | The agent engine pi-host serves, chosen once at start from `GIGACHAD_ENGINE` (contract engine-choice, "The setting"). |
| [`factoryGrants.ts`](engine/factoryGrants.ts.md)   | Issues, binds and revokes threads' grants on agent-factory's tool server via the factory CLI, recording bound grants. |
| [`index.ts`](engine/index.ts.md)                   | Serves harness-bridge's Engine (the t3 engine) to the backend: call, resolve and image routes and an event socket. |
| [`piService.ts`](engine/piService.ts.md)           | Keeper of the Pi engine service: run by run-pi-engine.sh as the main process of gigachad-bot-pi-engine.service (or of… |
| [`piThreads.ts`](engine/piThreads.ts.md)           | The Engine pi-host serves on the Pi engine (contract engine-choice, "Ids on pi"): harness-bridge's Pi engine composed… |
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
| [`EVENTS_PATH`](engine/index.ts.md#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `pi-host/src/engine/index.ts:111` |
| [`EngineBridge`](engine/index.ts.md#interface-EngineBridge) | type | ×1 | ×1 |  | `pi-host/src/engine/index.ts:126-145` |
| [`EngineSocketData`](engine/index.ts.md#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `pi-host/src/engine/index.ts:120-122` |
| [`FACTORY_GRANTS_FILE`](engine/factoryGrants.ts.md#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir. | `pi-host/src/engine/factoryGrants.ts:36` |
| [`ROLES_DIRECTORY`](engine/roleDefinition.ts.md#interface-ROLES_DIRECTORY) | constant | ×1 | ×1 | The repository's `roles/` folder. | `pi-host/src/engine/roleDefinition.ts:44` |
| [`ThreadConfig`](engine/roleDefinition.ts.md#interface-ThreadConfig) | type | ×1 | ×1 | A thread's record in the backend: its role name and deviations. | `pi-host/src/engine/roleDefinition.ts:64` |
| [`ThreadRecords`](engine/threadSetup.ts.md#interface-ThreadRecords) | type | ×1 | ×1 | The backend's thread records (contract thread-config, internal routes). | `pi-host/src/engine/threadSetup.ts:43-48` |
| [`callFactoryCli`](engine/factoryGrants.ts.md#interface-callFactoryCli) | function | ×1 | ×1 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `pi-host/src/engine/factoryGrants.ts:164-189` |
| [`chooseEngine`](engine/engineChoice.ts.md#interface-chooseEngine) | function | ×1 | ×1 | The engine `setting` names, with its state files in `stateDirectory`. | `pi-host/src/engine/engineChoice.ts:40-47` |
| [`configVersionStore`](engine/threadSetup.ts.md#interface-configVersionStore) | function | ×1 | ×1 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `pi-host/src/engine/threadSetup.ts:208-228` |
| [`createEngineBridge`](engine/index.ts.md#interface-createEngineBridge) | function | ×1 | ×2 |  | `pi-host/src/engine/index.ts:175-492` |
| [`createFactoryGrants`](engine/factoryGrants.ts.md#interface-createFactoryGrants) | function | ×1 | ×1 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `pi-host/src/engine/factoryGrants.ts:66-100` |

**`EVENTS_PATH`** · `pi-host/src/engine/index.ts:111` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

**`EngineBridge`** · `pi-host/src/engine/index.ts:126-145` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

**`EngineSocketData`** · `pi-host/src/engine/index.ts:120-122` · type · ×1 files · ×4 uses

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

**`ROLES_DIRECTORY`** · `pi-host/src/engine/roleDefinition.ts:44` · constant · ×1 files · ×1 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

**`ThreadConfig`** · `pi-host/src/engine/roleDefinition.ts:64` · type · ×1 files · ×1 uses

```ts
export type ThreadConfig
```

A thread's record in the backend: its role name and deviations.

**`ThreadRecords`** · `pi-host/src/engine/threadSetup.ts:43-48` · type · ×1 files · ×1 uses

```ts
export type ThreadRecords
```

The backend's thread records (contract thread-config, internal routes).

**`callFactoryCli`** · `pi-host/src/engine/factoryGrants.ts:164-189` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.

**`chooseEngine`** · `pi-host/src/engine/engineChoice.ts:40-47` · function · ×1 files · ×1 uses

```ts
export function chooseEngine(setting: string | undefined, stateDirectory: string, connectors: EngineConnectors = DEFAULT_CONNECTORS): EngineChoice
```

The engine `setting` names, with its state files in `stateDirectory`.

**`configVersionStore`** · `pi-host/src/engine/threadSetup.ts:208-228` · function · ×1 files · ×1 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

**`createEngineBridge`** · `pi-host/src/engine/index.ts:175-492` · function · ×1 files · ×2 uses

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

**`createFactoryGrants`** · `pi-host/src/engine/factoryGrants.ts:66-100` · function · ×1 files · ×1 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).
