# `genai-host/src/engine`

Connects the backend to the agent engine: starts agent threads by role, keeps their setup current and streams events.

The backend does not talk to the agent engine, the shared service that runs coding-agent sessions, directly; it goes through this layer over HTTP and a websocket. The layer turns a role name, and an agent (a named prompt with optional tools, skills, connectors and model of its own) when one was chosen, into a thread's full setup of model, instructions, skills and tools. `agents.ts` holds the registry of these agents, from the owner's agent files and the library of installed items; a preview opens a library of its own. The layer also serves the threads of a retired engine under their old ids; those not moved to the current engine can only be read.

A small keeper process (`piService.ts`), separate from genai-host, starts the engine and brings it back, so a restart of genai-host does not end running agent turns; with `GIGACHAD_ENGINE_DIR` set the bridge in `index.ts` starts an engine of its own that ends with genai-host's process group. genai-host's own tools use the bridge's `connection`: a call there that can start a turn waits until `serveTools` was called, and `serveTools` then runs the tool host's `started()`. Before a call that may start a thread's agent process, the bridge has `threadSetup.ts` apply a changed role or agent to a thread that is not running; if that fails, the turn still runs and the thread gets a notice. A new thread's tool access is issued before the thread is created and revoked when creation or binding fails. In a workspace's live preview, calls first pass a guard (`ownThreads.ts`) that refuses changes to the user's real threads. Applied setup versions, factory grants and a preview's own thread ids are kept in files, so they survive a restart.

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
| [`agents.ts`](engine/agents.ts.md)                 | Sets up which agents a thread can be: the registry over the user's own agent files and the installed library. |
| [`factoryGrants.ts`](engine/factoryGrants.ts.md)   | Gives agent threads access to the agent factory's tools and takes it back when the thread is deleted. |
| [`index.ts`](engine/index.ts.md)                   | Serves the agent engine to the backend over HTTP and websocket: threads, turns, live events, agents, images and skills. |
| [`modelAliases.ts`](engine/modelAliases.ts.md)     | Turns the model name an agent file uses, such as `sonnet`, into a model the engine lists. |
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
| [`ROLES_DIRECTORY`](engine/roleDefinition.ts.md#interface-ROLES_DIRECTORY) | constant | ×2 | ×2 |  | `genai-host/src/engine/roleDefinition.ts:26` |
| [`CALL_PATH`](engine/index.ts.md#interface-CALL_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:53` |
| [`EVENTS_PATH`](engine/index.ts.md#interface-EVENTS_PATH) | constant | ×1 | ×1 |  | `genai-host/src/engine/index.ts:72` |
| [`EngineBridge`](engine/index.ts.md#interface-EngineBridge) | type | ×1 | ×1 |  | `genai-host/src/engine/index.ts:105-116` |
| [`EngineSocketData`](engine/index.ts.md#interface-EngineSocketData) | type | ×1 | ×5 |  | `genai-host/src/engine/index.ts:77-87` |
| [`FACTORY_GRANTS_FILE`](engine/factoryGrants.ts.md#interface-FACTORY_GRANTS_FILE) | constant | ×1 | ×1 |  | `genai-host/src/engine/factoryGrants.ts:12` |
| [`backendThreadRecords`](engine/threadSetup.ts.md#interface-backendThreadRecords) | function | ×1 | ×1 |  | `genai-host/src/engine/threadSetup.ts:28-54` |
| [`callFactoryCli`](engine/factoryGrants.ts.md#interface-callFactoryCli) | function | ×1 | ×1 |  | `genai-host/src/engine/factoryGrants.ts:124-132` |
| [`configVersionStore`](engine/threadSetup.ts.md#interface-configVersionStore) | function | ×1 | ×1 | The config version each thread last applied, forgotten on restart without `statePath`. | `genai-host/src/engine/threadSetup.ts:230-246` |
| [`createEngineBridge`](engine/index.ts.md#interface-createEngineBridge) | function | ×1 | ×2 |  | `genai-host/src/engine/index.ts:189-537` |
| [`createFactoryGrants`](engine/factoryGrants.ts.md#interface-createFactoryGrants) | function | ×1 | ×1 | Without `statePath` the bound grants are forgotten on restart. | `genai-host/src/engine/factoryGrants.ts:43-89` |
| [`library`](engine/agents.ts.md#interface-library) | constant | ×1 | ×2 | The agents, skills and connectors installed on this machine, or in this preview. | `genai-host/src/engine/agents.ts:35` |
| [`listenAddress`](engine/index.ts.md#interface-listenAddress) | function | ×1 | ×1 | Where this genai-host listens. | `genai-host/src/engine/index.ts:134-140` |
| [`modelOfAlias`](engine/modelAliases.ts.md#interface-modelOfAlias) | function | ×1 | ×2 | The model of `modelIds` that `alias` names: of a family its newest, else the one of exactly that name. | `genai-host/src/engine/modelAliases.ts:39-46` |
| [`placeSetup`](engine/roleDefinition.ts.md#interface-placeSetup) | function | ×1 | ×1 | Rejects when `place` names a tool server other than `toolServer` or agent-factory's. | `genai-host/src/engine/roleDefinition.ts:138-152` |
| [`resolveThreadPlace`](engine/roleDefinition.ts.md#interface-resolveThreadPlace) | function | ×1 | ×1 | Rejects also when `options.hasPlugins` does. | `genai-host/src/engine/roleDefinition.ts:61-78` |
| [`warnWhenSlow`](engine/index.ts.md#interface-warnWhenSlow) | function | ×1 | ×1 | Logs `label` when it took long; `started` is a `performance.now()` time. | `genai-host/src/engine/index.ts:540-543` |

**`ROLES_DIRECTORY`** · `genai-host/src/engine/roleDefinition.ts:26` · constant · ×2 files · ×2 uses

```ts
export const ROLES_DIRECTORY
```

**`CALL_PATH`** · `genai-host/src/engine/index.ts:53` · constant · ×1 files · ×1 uses

```ts
export const CALL_PATH
```

**`EVENTS_PATH`** · `genai-host/src/engine/index.ts:72` · constant · ×1 files · ×1 uses

```ts
export const EVENTS_PATH
```

**`EngineBridge`** · `genai-host/src/engine/index.ts:105-116` · type · ×1 files · ×1 uses

```ts
export type EngineBridge
```

**`EngineSocketData`** · `genai-host/src/engine/index.ts:77-87` · type · ×1 files · ×5 uses

```ts
export type EngineSocketData
```

**`FACTORY_GRANTS_FILE`** · `genai-host/src/engine/factoryGrants.ts:12` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_GRANTS_FILE
```

**`backendThreadRecords`** · `genai-host/src/engine/threadSetup.ts:28-54` · function · ×1 files · ×1 uses

```ts
export function backendThreadRecords(requestBackend: BackendRequest): ThreadRecords
```

**`callFactoryCli`** · `genai-host/src/engine/factoryGrants.ts:124-132` · function · ×1 files · ×1 uses

```ts
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown>
```

**`configVersionStore`** · `genai-host/src/engine/threadSetup.ts:230-246` · function · ×1 files · ×1 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

The config version each thread last applied, forgotten on restart without `statePath`.

**`createEngineBridge`** · `genai-host/src/engine/index.ts:189-537` · function · ×1 files · ×2 uses

```ts
export function createEngineBridge({
  engineDirectory = process.env.GIGACHAD_ENGINE_DIR,
  perfInstance,
  connect = engineDirectory ? () => connectOwnEngine(engineDirectory, perfInstance) : connectPiThreads,
  rolesDirectory = ROLES_DIRECTORY,
  globalPlaceFile,
  previewPin: givenPin = PREVIEW_PIN,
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

**`createFactoryGrants`** · `genai-host/src/engine/factoryGrants.ts:43-89` · function · ×1 files · ×1 uses

```ts
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants
```

Without `statePath` the bound grants are forgotten on restart.

**`library`** · `genai-host/src/engine/agents.ts:35` · constant · ×1 files · ×2 uses

```ts
export const library
```

The agents, skills and connectors installed on this machine, or in this preview.

**`listenAddress`** · `genai-host/src/engine/index.ts:134-140` · function · ×1 files · ×1 uses

```ts
export function listenAddress(): { hostname: string; port: number }
```

Where this genai-host listens.

**`modelOfAlias`** · `genai-host/src/engine/modelAliases.ts:39-46` · function · ×1 files · ×2 uses

```ts
export function modelOfAlias(modelIds: readonly ModelId[], alias: string): ModelId | undefined
```

The model of `modelIds` that `alias` names: of a family its newest, else the one of exactly that name.

**`placeSetup`** · `genai-host/src/engine/roleDefinition.ts:138-152` · function · ×1 files · ×1 uses

```ts
export async function placeSetup(place: ResolvedPlace, toolServer?: ToolServer): Promise<PlaceSetup>
```

Rejects when `place` names a tool server other than `toolServer` or agent-factory's.

**`resolveThreadPlace`** · `genai-host/src/engine/roleDefinition.ts:61-78` · function · ×1 files · ×1 uses

```ts
export async function resolveThreadPlace(
  workspace: string,
  roleName: unknown,
  deviations: Deviations,
  options: PlaceOptions,
  agent?: ResolveOptions["agent"],
): Promise<ResolvedPlace>
```

Rejects also when `options.hasPlugins` does.

**`warnWhenSlow`** · `genai-host/src/engine/index.ts:540-543` · function · ×1 files · ×1 uses

```ts
export function warnWhenSlow(label: string, started: number, outcome: string | number): void
```

Logs `label` when it took long; `started` is a `performance.now()` time.
