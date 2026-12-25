# `genai-host/src/engine/threadSetup.ts`

Updates an existing agent thread to its role's current settings just before its next turn starts.

Without it a thread would keep the model, tools and instructions of the day it was created. Before a call that may start the thread's agent process, `rewind` and `removeTurn` excepted, the engine bridge waits for this refresh; it resolves the setup again and applies it only when its version changed.

Consumes:
- The backend's record of each thread's role and deviations
- The tool server's token state file and the recorded factory grants, to keep a thread's tool access
- The place resolver, which works out a role's current setup

Provides:
- A refresh that never fails its caller
- The last applied setup version of each thread
- The rule which thinking level a pinned preview model can run

Invariants:
- A running thread is left alone, and an unchanged version changes nothing
- A thread's harness never changes: when its role now names another one, its setup stays
- Existing tool grants are kept unless their tools differ; a fresh grant is bound before the definition is applied and revoked when that fails
- When the harness is still the thread's, the version is stored only after definition and model were applied
- Refreshes of one thread run one after another

State:
- The applied versions in the state file it is given, else in memory
- Threads already told about a failed refresh, in memory

Facts:
- The definition is never read back from the engine: the last bound token and the last recorded factory grant are what the thread has
- A thread without a backend record is adopted when it holds a tool token: role from the token, current model settings as deviations
- A failed refresh shows the thread one notice until a refresh succeeds, and the turn runs with the old setup, or with the new definition on the old model when only the model change failed
- When the harness differs the new version is still stored, so the mismatch is logged once per version
- Old tool tokens stay valid after a new one is bound, so a running agent process keeps its tools

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`genai-host/src/engine/roleDefinition.ts`](roleDefinition.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)
- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/backend.ts`](../tools/backend.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadRecords`](#interface-ThreadRecords) | type | ×2 | ×2 | The backend's thread records (contract thread-config, internal routes). | `genai-host/src/engine/threadSetup.ts:46-53` |
| [`configVersionStore`](#interface-configVersionStore) | function | ×2 | ×2 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `genai-host/src/engine/threadSetup.ts:237-253` |
| [`ConfigVersions`](#interface-ConfigVersions) | type | ×1 | ×1 | The config version each thread last applied. | `genai-host/src/engine/threadSetup.ts:56-60` |
| [`ThreadSetup`](#interface-ThreadSetup) | type | ×1 | ×1 |  | `genai-host/src/engine/threadSetup.ts:74-77` |
| [`createThreadSetup`](#interface-createThreadSetup) | function | ×1 | ×1 |  | `genai-host/src/engine/threadSetup.ts:90-117` |
| [`runnableThinking`](#interface-runnableThinking) | function | ×1 | ×1 | The thinking level to ask of the engine in place of `thinking` while `pinnedModel` is set. | `genai-host/src/engine/threadSetup.ts:220-234` |
| [`ThreadSetupOptions`](#interface-ThreadSetupOptions) | type | ×0 | ×0 |  | `genai-host/src/engine/threadSetup.ts:62-72` |

<a id="interface-ThreadRecords"></a>

**`ThreadRecords`** · `genai-host/src/engine/threadSetup.ts:46-53` · type · ×2 files · ×2 uses

```ts
export type ThreadRecords
```

The backend's thread records (contract thread-config, internal routes).

<a id="interface-configVersionStore"></a>

**`configVersionStore`** · `genai-host/src/engine/threadSetup.ts:237-253` · function · ×2 files · ×2 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

<a id="interface-ConfigVersions"></a>

**`ConfigVersions`** · `genai-host/src/engine/threadSetup.ts:56-60` · type · ×1 files · ×1 uses

```ts
export type ConfigVersions
```

The config version each thread last applied.

<a id="interface-ThreadSetup"></a>

**`ThreadSetup`** · `genai-host/src/engine/threadSetup.ts:74-77` · type · ×1 files · ×1 uses

```ts
export type ThreadSetup
```

<a id="interface-createThreadSetup"></a>

**`createThreadSetup`** · `genai-host/src/engine/threadSetup.ts:90-117` · function · ×1 files · ×1 uses

```ts
export function createThreadSetup(options: ThreadSetupOptions): ThreadSetup
```

<a id="interface-runnableThinking"></a>

**`runnableThinking`** · `genai-host/src/engine/threadSetup.ts:220-234` · function · ×1 files · ×1 uses

```ts
export async function runnableThinking(
  engine: Engine,
  pinnedModel: string | undefined,
  thinking: ThinkingLevel | undefined,
): Promise<ThinkingLevel | undefined>
```

The thinking level to ask of the engine in place of `thinking` while `pinnedModel` is set.

- A level the pinned model lacks becomes its nearest one, the lower of two equally near; undefined when it has none
- Without a pin, or for a model or level the engine does not know, `thinking` stays: the engine judges it

<a id="interface-ThreadSetupOptions"></a>

**`ThreadSetupOptions`** · `genai-host/src/engine/threadSetup.ts:62-72` · type · ×0 files · ×0 uses

```ts
export type ThreadSetupOptions
```
