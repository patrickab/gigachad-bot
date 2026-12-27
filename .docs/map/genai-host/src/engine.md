# `genai-host/src/engine`

Connects the backend to the agent engine: starts agent threads by role, keeps their setup current and streams events.

The backend does not talk to the agent engine, the shared service that runs coding-agent sessions, directly; it goes through this layer over HTTP and a websocket. The layer turns a role name, and an agent (a named prompt with optional tools, skills, connectors and model of its own) when one was chosen on top of it, into a thread's full setup of model, instructions, skills and tools. `agents.ts` holds the registry of these agents, which come from the owner's agent files and from the library of installed items, the machine's one or, in a review preview or a workspace's live preview, the preview's own; a model an agent names by family or name, such as `sonnet`, is looked up in the engine's model list by `modelAliases.ts`, and the base's model applies when the lookup finds none or fails. A connector, an MCP server an agent names, reaches the thread through a layer kind that genai-host's server hands to the registry; one that needs a login and has none is left out and reported as an issue. The layer also serves the threads of a retired engine under their old ids; those not moved to the current engine can only be read.

A small keeper process (`piService.ts`), separate from genai-host, starts the engine and brings it back, so a restart of genai-host does not end running agent turns. The bridge in `index.ts` connects to that engine on first use; with `GIGACHAD_ENGINE_DIR` set it starts an engine of its own in that folder instead, which ends with genai-host's process group. In a workspace's live preview, engine calls first pass a guard (`ownThreads.ts`) that refuses changes to the user's real threads. Sending a message and most other calls that may start an agent process then wait for `threadSetup.ts`, which, unless the thread is running, resolves the role and agent again and applies the setup only when its version changed; if that fails, for example because the agent was deleted, the turn still runs and the thread gets a notice. A new thread's tool access is issued before the thread is created and revoked when creation or binding fails, except a factory grant that was already bound. Applied setup versions, factory grants and the ids of a preview's own threads are kept in files, so they survive a restart.

## Boundaries

- The backend reaches the agent engine through this bridge, never directly
- genai-host's own tool server uses this bridge's guarded connection and opens no second one
- genai-host itself never starts or replaces the shared engine; that is left to the keeper process, or to the agent factory where its machine settings configure an engine
- The retired engine's stored threads are only read at runtime, except that renaming a moved thread blanks its stored title

## Where to change

- Let the backend call another engine method: `genai-host/src/engine/index.ts`, `genai-host/src/engine/ownThreads.ts`
- Change what a role or place file can set on a thread: `genai-host/src/engine/roleDefinition.ts`
- Change when a changed role or agent reaches threads that already exist: `genai-host/src/engine/index.ts`, `genai-host/src/engine/threadSetup.ts`
- Change how moved or frozen threads of the retired engine are listed, read or renamed: `genai-host/src/engine/piThreads.ts`, `genai-host/src/engine/threadsStore.ts`
- Change how fast the engine comes back after a crash: `genai-host/src/engine/index.ts`, `genai-host/src/engine/piService.ts`

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`agents.ts`](engine/agents.ts.md)                 | The agents a thread can be (contract agent-definition): genai-host's one agent registry, the machine's one library of… |
| [`factoryGrants.ts`](engine/factoryGrants.ts.md)   | Gives agent threads access to the agent factory's tools and takes it back when the thread is deleted. |
| [`index.ts`](engine/index.ts.md)                   | Serves the agent engine to the backend over HTTP and websocket: threads, turns, live events, agents, images and skills. |
| [`modelAliases.ts`](engine/modelAliases.ts.md)     | The model an agent written elsewhere names: a family (`sonnet`) or a full name (`claude-sonnet-4-5`), looked up in the… |
| [`ownThreads.ts`](engine/ownThreads.ts.md)         | Keeps a workspace's live preview from changing the user's real threads: it may change only threads it created. |
| [`piService.ts`](engine/piService.ts.md)           | Small keeper process that starts the shared agent engine and brings it back when it crashed or is outdated. |
| [`piThreads.ts`](engine/piThreads.ts.md)           | Shows threads of a retired agent engine next to the current ones, so every old thread keeps its id. |
| [`roleDefinition.ts`](engine/roleDefinition.ts.md) | Works out the full setup of an agent thread from its role, its agent, user and project settings and its own changes. |
| [`threadSetup.ts`](engine/threadSetup.ts.md)       | Updates an existing agent thread to the current settings of its role and agent just before its next turn starts. |
| [`threadsStore.ts`](engine/threadsStore.ts.md)     | Disk store for threads of the retired agent engine: which were moved to Pi, and read-only copies of the rest. |

## Entry points

- [`genai-host/src/engine/piService.ts`](engine/piService.ts.md) — Pi engine keeper process

## Imports from

- [`deploy/`](../../deploy.md)
- [`genai-host/src/`](../src.md)
- [`genai-host/src/gateway/`](gateway.md)
- [`genai-host/src/tools/`](tools.md)

## Imported by

- [`genai-host/src/`](../src.md)
- [`genai-host/src/tools/`](tools.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ROLES_DIRECTORY`](engine/roleDefinition.ts.md#interface-ROLES_DIRECTORY) | constant | ×2 | ×2 | The repository's `roles/` folder. | `genai-host/src/engine/roleDefinition.ts:51` |
| [`CALL_PATH`](engine/index.ts.md#interface-CALL_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:132` |
| [`EVENTS_PATH`](engine/index.ts.md#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:150` |
| [`EngineBridge`](engine/index.ts.md#interface-EngineBridge) | type | ×1 | ×1 |  | `genai-host/src/engine/index.ts:165-184` |
| [`EngineSocketData`](engine/index.ts.md#interface-EngineSocketData) | type | ×1 | ×5 | The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its… | `genai-host/src/engine/index.ts:159-161` |
| [`FACTORY_GRANTS_FILE`](engine/factoryGrants.ts.md#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 | The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir. | `genai-host/src/engine/factoryGrants.ts:38` |
| [`backendThreadRecords`](engine/threadSetup.ts.md#interface-backendThreadRecords) | function | ×1 | ×1 |  | `genai-host/src/engine/threadSetup.ts:61-87` |
| [`callFactoryCli`](engine/factoryGrants.ts.md#interface-callFactoryCli) | function | ×1 | ×1 | Run a factory action and answer its `result`; a failure is an `EngineError`. | `genai-host/src/engine/factoryGrants.ts:163-171` |
| [`configVersionStore`](engine/threadSetup.ts.md#interface-configVersionStore) | function | ×1 | ×1 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `genai-host/src/engine/threadSetup.ts:269-285` |
| [`createEngineBridge`](engine/index.ts.md#interface-createEngineBridge) | function | ×1 | ×2 |  | `genai-host/src/engine/index.ts:258-602` |
| [`createFactoryGrants`](engine/factoryGrants.ts.md#interface-createFactoryGrants) | function | ×1 | ×1 | Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). | `genai-host/src/engine/factoryGrants.ts:79-125` |
| [`library`](engine/agents.ts.md#interface-library) | constant | ×1 | ×2 | The agents, skills and connectors installed on this machine, or in this preview; nothing is read until asked. | `genai-host/src/engine/agents.ts:50-52` |
| [`listenAddress`](engine/index.ts.md#interface-listenAddress) | function | ×1 | ×1 | Where this genai-host listens: its server binds it, and an engine of its own calls its gateway there. | `genai-host/src/engine/index.ts:203-209` |
| [`warnWhenSlow`](engine/index.ts.md#interface-warnWhenSlow) | function | ×1 | ×1 | Log `label` when it took longer than `SLOW_REQUEST_MS` since `started`, a `performance.now()` time. | `genai-host/src/engine/index.ts:605-608` |

**`ROLES_DIRECTORY`** · `genai-host/src/engine/roleDefinition.ts:51` · constant · ×2 files · ×2 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

**`CALL_PATH`** · `genai-host/src/engine/index.ts:132` · constant · ×1 files · ×1 uses

```ts
export const CALL_PATH
```

**`EVENTS_PATH`** · `genai-host/src/engine/index.ts:150` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

**`EngineBridge`** · `genai-host/src/engine/index.ts:165-184` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

**`EngineSocketData`** · `genai-host/src/engine/index.ts:159-161` · type · ×1 files · ×5 uses

```ts
export type EngineSocketData
```

The data of one `/engine/events` socket; `isAwaitingResume` holds until its resume frame arrived, `stop` ends its
engine iteration, `drained` goes on with a relay that waits for the reader.

**`FACTORY_GRANTS_FILE`** · `genai-host/src/engine/factoryGrants.ts:38` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir.

**`backendThreadRecords`** · `genai-host/src/engine/threadSetup.ts:61-87` · function · ×1 files · ×1 uses

```ts
export function backendThreadRecords(requestBackend: BackendRequest): ThreadRecords
```

**`callFactoryCli`** · `genai-host/src/engine/factoryGrants.ts:163-171` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

Run a factory action and answer its `result`; a failure is an `EngineError`.

**`configVersionStore`** · `genai-host/src/engine/threadSetup.ts:269-285` · function · ×1 files · ×1 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

**`createEngineBridge`** · `genai-host/src/engine/index.ts:258-602` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge({
  engineDirectory = process.env.GIGACHAD_ENGINE_DIR,
  perfInstance,
  connect = engineDirectory ? () => connectOwnEngine(engineDirectory, perfInstance) : connectPiThreads,
  rolesDirectory = ROLES_DIRECTORY,
  globalPlaceFile,
  pinnedModel = PREVIEW_MODEL,
  factoryGrants = createFactoryGrants(),
  configVersions = configVersionStore(),
  ownThreadsFile = process.env.GIGACHAD_OWN_THREADS_FILE,
  skillLibrary,
  agentsDirectory,
  promptsDirectory,
  installed,
  connectorLayer,
}: EngineBridgeOptions = {}): EngineBridge
```

**`createFactoryGrants`** · `genai-host/src/engine/factoryGrants.ts:79-125` · function · ×1 files · ×1 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one).

**`library`** · `genai-host/src/engine/agents.ts:50-52` · constant · ×1 files · ×2 uses

```ts
export const library
```

The agents, skills and connectors installed on this machine, or in this preview; nothing is read until asked.

**`listenAddress`** · `genai-host/src/engine/index.ts:203-209` · function · ×1 files · ×1 uses

```ts
export function listenAddress(): { hostname: string; port: number }
```

Where this genai-host listens: its server binds it, and an engine of its own calls its gateway there.

**`warnWhenSlow`** · `genai-host/src/engine/index.ts:605-608` · function · ×1 files · ×1 uses

```ts
export function warnWhenSlow(label: string, started: number, outcome: string | number): void
```

Log `label` when it took longer than `SLOW_REQUEST_MS` since `started`, a `performance.now()` time.
