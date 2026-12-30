# `packages/agent-factory/src/plan/graph-apply.ts`

Applies a batch of changes to plan goals, links and moves between plans, completely or not at all.

Supervisors, architects and orchestrators change how goals of open plans wait for each other through this one path behind `graph.apply`. It checks the batch against what others wrote meanwhile and against the author's rights, writes it, starts approved plans that gained a goal and answers with notes on the consequences.

Consumes:
- Batch rules and the record edits from `wave-graph/goal-batch.ts`
- The open plans' graph and goal contracts (`graph.ts`)
- The specification and plan logs of the brainstorm, and the plan-records lock
- Holding and removing the unstarted waves of moved goals (`wave-remove.ts`)

Provides:
- `applyGraph`: answers the new revision, the changed goals, the affected plans and notes (lost contracts, plans newly made to wait, changes by others, plans that did not start)
- A refused batch names every fault; a stale one says to read `graph.get` again
- Authors' limits: an architect links goals of all open plans but not a started goal of another plan, an orchestrator only goals of its wave, and neither moves goals; a supervisor has no limit here

Invariants:
- Order of a write: plan-records lock, unstarted waves of moved goals held, then one append to the specification log in which all checks run before those waves are removed and the edits written
- The plan-records lock is not reentrant, so what may take it (`withLinksChanged`'s follow-up, `startApprovedPlan`) runs after it is free
- A record is stale only through log lines written on it after the batch's revision
- Once written the batch is never undone: a failed plan start is a note, a graph that cannot be read back is a `failed` error saying the batch stands

Facts:
- A cut after the waves were removed leaves goals without a wave, which the sweep of due plans declares again, never a goal with two
- A started goal cannot be moved; a goal cannot move between an approved and an unapproved plan; an approved plan cannot be left without a goal
- A wave that serves several goals moves only when all of them move to the same plan
- A supervisor's edit of a goal with no owner makes that session its owner
- A revision the logs have not reached is refused as `invalid`, because nothing would ever be stale against it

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
| [`GraphAuthor`](#interface-GraphAuthor) | type | ×1 | ×2 |  | `packages/agent-factory/src/plan/graph-apply.ts:28-32` |
| [`GraphChange`](../wave-graph/goal-batch.ts.md#interface-GraphChange) | re-export | ×1 | ×2 | from packages/agent-factory/src/wave-graph/goal-batch.ts | `packages/agent-factory/src/plan/graph-apply.ts:26` |
| [`applyGraph`](#interface-applyGraph) | function | ×1 | ×1 | Writes the batch and lets the factory act on it; `context.env` is the environment of the runners that starts. | `packages/agent-factory/src/plan/graph-apply.ts:65-75` |

<a id="interface-GraphApplied"></a>

**`GraphApplied`** · `packages/agent-factory/src/plan/graph-apply.ts:34-43` · type · ×1 files · ×1 uses

```ts
export type GraphApplied
```

<a id="interface-GraphAuthor"></a>

**`GraphAuthor`** · `packages/agent-factory/src/plan/graph-apply.ts:28-32` · type · ×1 files · ×2 uses

```ts
export type GraphAuthor
```

<a id="interface-GraphChange"></a>

**`GraphChange`** · `packages/agent-factory/src/plan/graph-apply.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`packages/agent-factory/src/wave-graph/goal-batch.ts`](../wave-graph/goal-batch.ts.md#interface-GraphChange)

<a id="interface-applyGraph"></a>

**`applyGraph`** · `packages/agent-factory/src/plan/graph-apply.ts:65-75` · function · ×1 files · ×1 uses

```ts
export async function applyGraph(repo: string, batch: GraphBatch, author: GraphAuthor, { env }: { env?: RunnerEnv }): Promise<GraphApplied>
```

Writes the batch and lets the factory act on it; `context.env` is the environment of the runners that starts.
