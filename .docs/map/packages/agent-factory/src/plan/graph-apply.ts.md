# `packages/agent-factory/src/plan/graph-apply.ts`

Changes the graph of the open plans in one batch, completely or not at all (contracts graph-action, graph-batch): links…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](graph.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](link-changes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-batch.ts`](../wave-graph/goal-batch.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-graph.ts`](../actions/actions-graph.ts.md)
- [`packages/agent-factory/src/actions/calling-agent.ts`](../actions/calling-agent.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GraphApplied`](#interface-GraphApplied) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/graph-apply.ts:34-43` |
| [`GraphAuthor`](#interface-GraphAuthor) | type | ×1 | ×2 |  | `packages/agent-factory/src/plan/graph-apply.ts:27-32` |
| [`GraphChange`](../wave-graph/goal-batch.ts.md#interface-GraphChange) | re-export | ×1 | ×2 | from packages/agent-factory/src/wave-graph/goal-batch.ts | `packages/agent-factory/src/plan/graph-apply.ts:25` |
| [`applyGraph`](#interface-applyGraph) | function | ×1 | ×1 | Writes the batch and lets the factory act on it; `context.env` is the environment of the runners that starts. | `packages/agent-factory/src/plan/graph-apply.ts:57-67` |

<a id="interface-GraphApplied"></a>

**`GraphApplied`** · `packages/agent-factory/src/plan/graph-apply.ts:34-43` · type · ×1 files · ×1 uses

```ts
export type GraphApplied
```

<a id="interface-GraphAuthor"></a>

**`GraphAuthor`** · `packages/agent-factory/src/plan/graph-apply.ts:27-32` · type · ×1 files · ×2 uses

```ts
export type GraphAuthor
```

<a id="interface-GraphChange"></a>

**`GraphChange`** · `packages/agent-factory/src/plan/graph-apply.ts:25` · re-export · ×1 files · ×2 uses

Defined in [`packages/agent-factory/src/wave-graph/goal-batch.ts`](../wave-graph/goal-batch.ts.md#interface-GraphChange)

<a id="interface-applyGraph"></a>

**`applyGraph`** · `packages/agent-factory/src/plan/graph-apply.ts:57-67` · function · ×1 files · ×1 uses

```ts
export async function applyGraph(repo: string, batch: GraphBatch, author: GraphAuthor, { env }: { env?: RunnerEnv }): Promise<GraphApplied>
```

Writes the batch and lets the factory act on it; `context.env` is the environment of the runners that starts.
