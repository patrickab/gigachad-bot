# `pi-host/src/engine/forkDefinition.ts`

A thread's agent definition as the t3 fork stores it: harness-bridge's translation of an `AgentDefinition` into the…

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](threadSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ForkDefinitionStore`](#interface-ForkDefinitionStore) | type | ×2 | ×2 | The fork's stored definitions of threads. | `pi-host/src/engine/forkDefinition.ts:36-41` |
| [`forkDefinition`](#interface-forkDefinition) | function | ×1 | ×1 | The fork's body for `agent` on `harness`; rejects what that harness cannot load. | `pi-host/src/engine/forkDefinition.ts:75-88` |
| [`forkDefinitionStore`](#interface-forkDefinitionStore) | function | ×1 | ×1 | The fork at `url` under the token `readToken` answers, its stored files in `directory`. | `pi-host/src/engine/forkDefinition.ts:100-134` |
| [`isSameForkDefinition`](#interface-isSameForkDefinition) | function | ×1 | ×1 | Whether the fork's stored `stored` is `built`, compared as parsed JSON with `mcpServers` in any order. | `pi-host/src/engine/forkDefinition.ts:91-97` |
| [`ForkDefinition`](#interface-ForkDefinition) | type | ×0 | ×0 | The body of the fork's agent-definition PUT, and of its stored file. | `pi-host/src/engine/forkDefinition.ts:26-33` |

<a id="interface-ForkDefinitionStore"></a>

**`ForkDefinitionStore`** · `pi-host/src/engine/forkDefinition.ts:36-41` · type · ×2 files · ×2 uses

```ts
export type ForkDefinitionStore
```

The fork's stored definitions of threads.

<a id="interface-forkDefinition"></a>

**`forkDefinition`** · `pi-host/src/engine/forkDefinition.ts:75-88` · function · ×1 files · ×1 uses

```ts
export async function forkDefinition(harness: HarnessId, agent: AgentDefinition): Promise<ForkDefinition>
```

The fork's body for `agent` on `harness`; rejects what that harness cannot load.

<a id="interface-forkDefinitionStore"></a>

**`forkDefinitionStore`** · `pi-host/src/engine/forkDefinition.ts:100-134` · function · ×1 files · ×1 uses

```ts
export function forkDefinitionStore(options: { url: string; readToken: () => Promise<string>; directory: string }): ForkDefinitionStore
```

The fork at `url` under the token `readToken` answers, its stored files in `directory`.

<a id="interface-isSameForkDefinition"></a>

**`isSameForkDefinition`** · `pi-host/src/engine/forkDefinition.ts:91-97` · function · ×1 files · ×1 uses

```ts
export function isSameForkDefinition(stored: ForkDefinition, built: ForkDefinition): boolean
```

Whether the fork's stored `stored` is `built`, compared as parsed JSON with `mcpServers` in any order.

<a id="interface-ForkDefinition"></a>

**`ForkDefinition`** · `pi-host/src/engine/forkDefinition.ts:26-33` · type · ×0 files · ×0 uses

```ts
export type ForkDefinition
```

The body of the fork's agent-definition PUT, and of its stored file.
