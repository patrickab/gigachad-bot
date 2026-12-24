# `genai-host/src/engine/threadSetup.ts`

Turn-start refresh (contract thread-config): before an engine call that can start a role thread's agent process, the…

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
| [`ThreadRecords`](#interface-ThreadRecords) | type | ×2 | ×2 | The backend's thread records (contract thread-config, internal routes). | `genai-host/src/engine/threadSetup.ts:45-52` |
| [`configVersionStore`](#interface-configVersionStore) | function | ×2 | ×2 | Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. | `genai-host/src/engine/threadSetup.ts:236-252` |
| [`ConfigVersions`](#interface-ConfigVersions) | type | ×1 | ×1 | The config version each thread last applied. | `genai-host/src/engine/threadSetup.ts:55-59` |
| [`ThreadSetup`](#interface-ThreadSetup) | type | ×1 | ×1 |  | `genai-host/src/engine/threadSetup.ts:73-76` |
| [`createThreadSetup`](#interface-createThreadSetup) | function | ×1 | ×1 |  | `genai-host/src/engine/threadSetup.ts:89-116` |
| [`runnableThinking`](#interface-runnableThinking) | function | ×1 | ×1 | The thinking level to ask of the engine in place of `thinking` while `pinnedModel` is set. | `genai-host/src/engine/threadSetup.ts:219-233` |
| [`ThreadSetupOptions`](#interface-ThreadSetupOptions) | type | ×0 | ×0 |  | `genai-host/src/engine/threadSetup.ts:61-71` |

<a id="interface-ThreadRecords"></a>

**`ThreadRecords`** · `genai-host/src/engine/threadSetup.ts:45-52` · type · ×2 files · ×2 uses

```ts
export type ThreadRecords
```

The backend's thread records (contract thread-config, internal routes).

<a id="interface-configVersionStore"></a>

**`configVersionStore`** · `genai-host/src/engine/threadSetup.ts:236-252` · function · ×2 files · ×2 uses

```ts
export function configVersionStore(statePath?: string): ConfigVersions
```

Versions kept in `statePath`, read on first use and written whole after each change; in memory without one.

<a id="interface-ConfigVersions"></a>

**`ConfigVersions`** · `genai-host/src/engine/threadSetup.ts:55-59` · type · ×1 files · ×1 uses

```ts
export type ConfigVersions
```

The config version each thread last applied.

<a id="interface-ThreadSetup"></a>

**`ThreadSetup`** · `genai-host/src/engine/threadSetup.ts:73-76` · type · ×1 files · ×1 uses

```ts
export type ThreadSetup
```

<a id="interface-createThreadSetup"></a>

**`createThreadSetup`** · `genai-host/src/engine/threadSetup.ts:89-116` · function · ×1 files · ×1 uses

```ts
export function createThreadSetup(options: ThreadSetupOptions): ThreadSetup
```

<a id="interface-runnableThinking"></a>

**`runnableThinking`** · `genai-host/src/engine/threadSetup.ts:219-233` · function · ×1 files · ×1 uses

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

**`ThreadSetupOptions`** · `genai-host/src/engine/threadSetup.ts:61-71` · type · ×0 files · ×0 uses

```ts
export type ThreadSetupOptions
```
