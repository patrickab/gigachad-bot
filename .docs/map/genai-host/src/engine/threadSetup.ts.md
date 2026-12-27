# `genai-host/src/engine/threadSetup.ts`

Updates an existing agent thread to the current settings of its role and agent just before its next turn starts.

Without it a thread would keep the model, tools and instructions of the day it was created. Before a call that may start the thread's agent process, `rewind` and `removeTurn` excepted, the engine bridge waits for this refresh; it applies the resolved setup only when its version changed.

Consumes:
- The backend's record of each thread's role, deviations and agent, and its answer whether a project has plugins
- The tool server's grant last bound to a thread and the recorded factory grants
- The place resolver

Provides:
- A refresh that never fails its caller
- The last applied setup version of each thread
- The rule which thinking level a pinned preview model can run

Invariants:
- A running thread is left alone, and an unchanged version changes nothing
- A thread's harness never changes: when its role now names another one, its setup stays
- A thread keeps the agent version its record names
- Existing tool grants are kept unless their tools differ; a fresh grant is bound before the definition is applied
- Refreshes of one thread run one after another

State:
- The applied versions in the state file it is given, else in memory
- Threads already told about a failed refresh, in memory

Facts:
- When applying fails, fresh grants are revoked by id; for a factory grant, already bound, the factory drops nothing by id, while the local record of it is removed, so its token stays valid
- A plugin lookup that fails or exceeds 3 seconds counts as no plugin, so a refresh then applies a definition without the plugin tools
- The definition is never read back from the engine
- A thread without a backend record is adopted when it holds a tool grant
- A failed refresh shows one notice until a refresh succeeds; the turn runs with the old setup, or with the new definition on the old model when only the model change failed
- When the harness differs the new version is still stored
- Old tool tokens stay valid after a new one is bound

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/agents.ts`](agents.ts.md)
- [`genai-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`genai-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`genai-host/src/gateway/previewModel.ts`](../gateway/previewModel.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/backend.ts`](../tools/backend.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)
- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`configVersionStore`](#interface-configVersionStore) | function | ×2 | ×2 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `genai-host/src/engine/threadSetup.ts:270-286` |
| [`ConfigVersions`](#interface-ConfigVersions) | type | ×1 | ×1 | The config version each thread last applied. | `genai-host/src/engine/threadSetup.ts:91-95` |
| [`ThreadRecords`](#interface-ThreadRecords) | type | ×1 | ×1 | The backend's thread records (contract thread-config, internal routes). | `genai-host/src/engine/threadSetup.ts:53-60` |
| [`ThreadSetup`](#interface-ThreadSetup) | type | ×1 | ×1 |  | `genai-host/src/engine/threadSetup.ts:108-111` |
| [`backendThreadRecords`](#interface-backendThreadRecords) | function | ×1 | ×1 |  | `genai-host/src/engine/threadSetup.ts:62-88` |
| [`createThreadSetup`](#interface-createThreadSetup) | function | ×1 | ×1 |  | `genai-host/src/engine/threadSetup.ts:121-148` |
| [`runnableThinking`](#interface-runnableThinking) | function | ×1 | ×1 | The thinking level to ask of the engine in place of `thinking` for a thread on `modelId` under the preview model pin. | `genai-host/src/engine/threadSetup.ts:253-267` |
| [`ThreadSetupOptions`](#interface-ThreadSetupOptions) | type | ×0 | ×0 |  | `genai-host/src/engine/threadSetup.ts:97-106` |

<a id="interface-configVersionStore"></a>

**`configVersionStore`** · `genai-host/src/engine/threadSetup.ts:270-286` · function · ×2 files · ×2 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

<a id="interface-ConfigVersions"></a>

**`ConfigVersions`** · `genai-host/src/engine/threadSetup.ts:91-95` · type · ×1 files · ×1 uses

```ts
export type ConfigVersions
```

The config version each thread last applied.

<a id="interface-ThreadRecords"></a>

**`ThreadRecords`** · `genai-host/src/engine/threadSetup.ts:53-60` · type · ×1 files · ×1 uses

```ts
export type ThreadRecords
```

The backend's thread records (contract thread-config, internal routes).

<a id="interface-ThreadSetup"></a>

**`ThreadSetup`** · `genai-host/src/engine/threadSetup.ts:108-111` · type · ×1 files · ×1 uses

```ts
export type ThreadSetup
```

<a id="interface-backendThreadRecords"></a>

**`backendThreadRecords`** · `genai-host/src/engine/threadSetup.ts:62-88` · function · ×1 files · ×1 uses

```ts
export function backendThreadRecords(requestBackend: BackendRequest): ThreadRecords
```

<a id="interface-createThreadSetup"></a>

**`createThreadSetup`** · `genai-host/src/engine/threadSetup.ts:121-148` · function · ×1 files · ×1 uses

```ts
export function createThreadSetup(options: ThreadSetupOptions): ThreadSetup
```

<a id="interface-runnableThinking"></a>

**`runnableThinking`** · `genai-host/src/engine/threadSetup.ts:253-267` · function · ×1 files · ×1 uses

```ts
export async function runnableThinking(
  engine: Engine,
  modelId: string,
  thinking: ThinkingLevel | undefined,
): Promise<ThinkingLevel | undefined>
```

The thinking level to ask of the engine in place of `thinking` for a thread on `modelId` under the preview model pin.

- A level the model lacks becomes its nearest one, the lower of two equally near; undefined when it has none
- For a model or level the engine does not know, `thinking` stays: the engine judges it

<a id="interface-ThreadSetupOptions"></a>

**`ThreadSetupOptions`** · `genai-host/src/engine/threadSetup.ts:97-106` · type · ×0 files · ×0 uses

```ts
export type ThreadSetupOptions
```
