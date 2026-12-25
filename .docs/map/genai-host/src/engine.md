# `genai-host/src/engine`

Connects the backend to the agent engine: starts agent threads by role, keeps their setup current and streams events.

The backend does not talk to the agent engine, the shared service that runs coding-agent sessions, directly; it goes through this layer over HTTP and a websocket. The layer turns a plain role name into a thread's full setup of model, instructions, skills and tools, and serves the threads of a retired engine under their old ids; those not moved to the current engine can only be read.

A small keeper process (`piService.ts`), separate from genai-host, starts the engine and brings it back, so a restart of genai-host does not end running agent turns. The bridge in `index.ts` connects to that engine on first use. In a workspace's live preview, engine calls first pass a guard (`ownThreads.ts`) that refuses changes to the user's real threads. Sending a message and most other calls that may start an agent process then wait for `threadSetup.ts`, which, unless the thread is running, resolves the role again and applies the setup only when its version changed; if that fails, the turn still runs and the thread gets a notice. A new thread's tool access is issued before the thread is created and revoked when creation or binding fails, except a factory grant that was already bound. Applied setup versions, factory grants and the ids of a preview's own threads are kept in files, so they survive a restart.

## Boundaries

- The backend reaches the agent engine through this bridge, never directly
- genai-host's own tool server uses this bridge's guarded connection and opens no second one
- genai-host itself never starts or replaces the engine; that is left to the keeper process, or to the agent factory where its machine settings configure an engine
- The retired engine's stored threads are only read at runtime, except that renaming a moved thread blanks its stored title

## Where to change

- Let the backend call another engine method: `genai-host/src/engine/index.ts`, `genai-host/src/engine/ownThreads.ts`
- Change what a role or place file can set on a thread: `genai-host/src/engine/roleDefinition.ts`
- Change when a changed role reaches threads that already exist: `genai-host/src/engine/index.ts`, `genai-host/src/engine/threadSetup.ts`
- Change how moved or frozen threads of the retired engine are listed, read or renamed: `genai-host/src/engine/piThreads.ts`, `genai-host/src/engine/threadsStore.ts`
- Change how fast the engine comes back after a crash: `genai-host/src/engine/index.ts`, `genai-host/src/engine/piService.ts`

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`factoryGrants.ts`](engine/factoryGrants.ts.md)   | Gives agent threads access to the agent factory's tools and takes it back when the thread is deleted. |
| [`index.ts`](engine/index.ts.md)                   | Serves the agent engine to the backend over HTTP and websocket: threads, turns, live events, images and skills. |
| [`ownThreads.ts`](engine/ownThreads.ts.md)         | Keeps a workspace's live preview from changing the user's real threads: it may change only threads it created. |
| [`piService.ts`](engine/piService.ts.md)           | Small keeper process that starts the shared agent engine and brings it back when it crashed or is outdated. |
| [`piThreads.ts`](engine/piThreads.ts.md)           | Shows threads of a retired agent engine next to the current ones, so every old thread keeps its id. |
| [`roleDefinition.ts`](engine/roleDefinition.ts.md) | Works out the full setup of an agent thread from its role, the user's and project's settings and its own changes. |
| [`threadSetup.ts`](engine/threadSetup.ts.md)       | Updates an existing agent thread to its role's current settings just before its next turn starts. |
| [`threadsStore.ts`](engine/threadsStore.ts.md)     | Disk store for threads of the retired agent engine: which were moved to Pi, and read-only copies of the rest. |

## Entry points

- [`genai-host/src/engine/piService.ts`](engine/piService.ts.md) — Pi engine keeper process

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
| [`CALL_PATH`](engine/index.ts.md#interface-CALL_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:113` |
| [`EVENTS_PATH`](engine/index.ts.md#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:130` |
| [`EngineBridge`](engine/index.ts.md#interface-EngineBridge) | type | ×1 | ×1 |  | `genai-host/src/engine/index.ts:145-164` |
| [`EngineSocketData`](engine/index.ts.md#interface-EngineSocketData) | type | ×1 | ×4 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `genai-host/src/engine/index.ts:139-141` |
| [`FACTORY_GRANTS_FILE`](engine/factoryGrants.ts.md#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir. | `genai-host/src/engine/factoryGrants.ts:39` |
| [`ROLES_DIRECTORY`](engine/roleDefinition.ts.md#interface-ROLES_DIRECTORY) | constant | ×1 | ×1 | The repository's `roles/` folder. | `genai-host/src/engine/roleDefinition.ts:48` |
| [`ThreadConfig`](engine/roleDefinition.ts.md#interface-ThreadConfig) | type | ×1 | ×1 | A thread's record in the backend: its role name and deviations. | `genai-host/src/engine/roleDefinition.ts:67` |
| [`ThreadRecords`](engine/threadSetup.ts.md#interface-ThreadRecords) | type | ×1 | ×1 | The backend's thread records (contract thread-config, internal routes). | `genai-host/src/engine/threadSetup.ts:46-53` |
| [`callFactoryCli`](engine/factoryGrants.ts.md#interface-callFactoryCli) | function | ×1 | ×1 | Run `factory &lt;action> '&lt;params>' --call` and answer its `result`. | `genai-host/src/engine/factoryGrants.ts:167-192` |
| [`configVersionStore`](engine/threadSetup.ts.md#interface-configVersionStore) | function | ×1 | ×1 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `genai-host/src/engine/threadSetup.ts:237-253` |
| [`createEngineBridge`](engine/index.ts.md#interface-createEngineBridge) | function | ×1 | ×2 |  | `genai-host/src/engine/index.ts:194-485` |
| [`createFactoryGrants`](engine/factoryGrants.ts.md#interface-createFactoryGrants) | function | ×1 | ×1 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `genai-host/src/engine/factoryGrants.ts:83-129` |
| [`warnWhenSlow`](engine/index.ts.md#interface-warnWhenSlow) | function | ×1 | ×1 | Log `label` when it took longer than `SLOW_REQUEST_MS` since `started`, a `performance.now()` time. | `genai-host/src/engine/index.ts:488-491` |

**`CALL_PATH`** · `genai-host/src/engine/index.ts:113` · constant · ×1 files · ×1 uses

```ts
export const CALL_PATH
```

**`EVENTS_PATH`** · `genai-host/src/engine/index.ts:130` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

**`EngineBridge`** · `genai-host/src/engine/index.ts:145-164` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

**`EngineSocketData`** · `genai-host/src/engine/index.ts:139-141` · type · ×1 files · ×4 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration.

**`FACTORY_GRANTS_FILE`** · `genai-host/src/engine/factoryGrants.ts:39` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir.

**`ROLES_DIRECTORY`** · `genai-host/src/engine/roleDefinition.ts:48` · constant · ×1 files · ×1 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

**`ThreadConfig`** · `genai-host/src/engine/roleDefinition.ts:67` · type · ×1 files · ×1 uses

```ts
export type ThreadConfig
```

A thread's record in the backend: its role name and deviations.

**`ThreadRecords`** · `genai-host/src/engine/threadSetup.ts:46-53` · type · ×1 files · ×1 uses

```ts
export type ThreadRecords
```

The backend's thread records (contract thread-config, internal routes).

**`callFactoryCli`** · `genai-host/src/engine/factoryGrants.ts:167-192` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run `factory <action> '<params>' --call` and answer its `result`.

**`configVersionStore`** · `genai-host/src/engine/threadSetup.ts:237-253` · function · ×1 files · ×1 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

**`createEngineBridge`** · `genai-host/src/engine/index.ts:194-485` · function · ×1 files · ×2 uses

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

**`createFactoryGrants`** · `genai-host/src/engine/factoryGrants.ts:83-129` · function · ×1 files · ×1 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).

**`warnWhenSlow`** · `genai-host/src/engine/index.ts:488-491` · function · ×1 files · ×1 uses

```ts
export function warnWhenSlow(label: string, started: number, outcome: string | number): void
```

Log `label` when it took longer than `SLOW_REQUEST_MS` since `started`, a `performance.now()` time.
