# `genai-host/src/engine/threadSetup.ts`

Updates an existing agent thread to the current settings of its role and agent just before its next turn starts.

Without it a thread would keep the model, tools and instructions of the day it was created. The engine bridge waits for this refresh before calls that may start the thread's agent process; it applies the setup only when its version changed.

Consumes:
- The backend's record of each thread's role, deviations and agent, and its answer whether a project has plugins
- The tool server's latest grant of a thread and the recorded factory grants
- The place resolver

Provides:
- A refresh that never fails its caller
- The last applied setup version of each thread
- The rule which thinking level a pinned preview model can run

Invariants:
- genai-host never reads a definition back from the engine, so a refresh takes a thread's grants from the tool server's `latestGrant` and the factory grant record
- `setAgent` takes effect at the next start of the thread's agent process
- A thread's harness never changes: a place on another harness applies nothing, but its version is still stored
- Otherwise the version is stored only after `setAgent` and `setModel` both succeed
- A thread without a backend record is adopted only if it has a bound gigachad grant
- A failed plugin lookup (3 second limit) fails the refresh, so the thread keeps its setup
- A running thread is left alone, and refreshes of one thread run one after another

State:
- The applied versions in the state file it is given, else in memory
- Threads already told about a failed refresh, in memory

Facts:
- Existing tool grants are kept unless their tools differ; a fresh grant is bound before the definition is applied
- When applying fails the fresh grants are revoked by id; a factory of an older release or a restarted tool server keeps an already bound one until it is revoked by session
- A failed refresh shows one notice until a refresh succeeds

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
