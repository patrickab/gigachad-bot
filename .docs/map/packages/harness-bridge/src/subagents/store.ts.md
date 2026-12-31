# `packages/harness-bridge/src/subagents/store.ts`

The subagents' store: one SQLite file. Every write is durable when its call returns, and only one store per file can be…

## Directory

- [`packages/harness-bridge/src/subagents/`](../subagents.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/subagents/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/subagents/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isEnded`](#interface-isEnded) | function | ×1 | ×5 |  | `packages/harness-bridge/src/subagents/store.ts:56-58` |
| [`openSubagentStore`](#interface-openSubagentStore) | function | ×1 | ×1 | Creates the file and its directory when missing; rejects while another store holds it or when its format is unknown. | `packages/harness-bridge/src/subagents/store.ts:61-78` |
| [`SubagentStore`](#interface-SubagentStore) | interface | ×0 | ×0 |  | `packages/harness-bridge/src/subagents/store.ts:28-54` |

<a id="interface-isEnded"></a>

**`isEnded`** · `packages/harness-bridge/src/subagents/store.ts:56-58` · function · ×1 files · ×5 uses

```ts
export function isEnded({ state }: Pick<Subagent, "state">): boolean
```

<a id="interface-openSubagentStore"></a>

**`openSubagentStore`** · `packages/harness-bridge/src/subagents/store.ts:61-78` · function · ×1 files · ×1 uses

```ts
export async function openSubagentStore(statePath: string): Promise<SubagentStore>
```

Creates the file and its directory when missing; rejects while another store holds it or when its format is unknown.

<a id="interface-SubagentStore"></a>

**`SubagentStore`** · `packages/harness-bridge/src/subagents/store.ts:28-54` · interface · ×0 files · ×0 uses

```ts
export interface SubagentStore
```
