# `packages/agent-factory/src/wave-graph/goal-batch.ts`

Rules that turn a batch of changes to the plans' goal graph into record writes, or say why the batch may not happen.

A batch links, unlinks and moves goals between plans, and is judged only on the state it ends in, so it can turn a link around or move two linked goals although one change alone would close a loop. It only computes on values: who may change what, whether a goal has started and whether a record is stale are left to the caller.

Consumes:
- The rules of goal links: how a record's links are read (implied ones included), written and judged
- All live specification records and the plan name of each open plan record id, handed in by the caller

Provides:
- Faults that make a batch malformed whatever the records hold: an empty batch, a blank or multi-line reason, two changes setting the same link or the same goal's plan
- At most one write per goal, its reason the distinct reasons of its changes on one line
- Every fault found against the records, with the link and loop faults of the end state for the edited goals
- A move that would change the links a record without `after` implies writes those links out, so the move does not alter them

Invariants:
- Moves are drafted and implied links written out before link changes are applied on top

Facts:
- Linking goals that are already linked replaces the reason and is no fault
- Unlinking a link that is not there, linking to an unknown goal and moving a goal into the plan it is in are faults
- The target of a `link` is checked against the known goals before it is stored, since a stored line would read an id with a colon as an id and a reason

## Directory

- [`packages/agent-factory/src/wave-graph/`](../wave-graph.md)

## Imports

- [`packages/agent-factory/src/wave-graph/goal-links.ts`](goal-links.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/graph-apply.ts`](../plan/graph-apply.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GraphChange`](#interface-GraphChange) | type | ×2 | ×7 |  | `packages/agent-factory/src/wave-graph/goal-batch.ts:11-15` |
| [`GoalEdit`](#interface-GoalEdit) | type | ×1 | ×2 | One write of a goal's record; `reason` holds the reasons of all its changes, one line. | `packages/agent-factory/src/wave-graph/goal-batch.ts:18` |
| [`batchFaults`](#interface-batchFaults) | function | ×1 | ×1 | Why the batch is malformed whatever the records hold (code `invalid`): empty, a blank or multi-line reason, two changes… | `packages/agent-factory/src/wave-graph/goal-batch.ts:36-41` |
| [`goalEdits`](#interface-goalEdits) | function | ×1 | ×1 | The edits that lead to the batch's end state, at most one per goal, and every fault by the records (code `refused`),… | `packages/agent-factory/src/wave-graph/goal-batch.ts:113-122` |

<a id="interface-GraphChange"></a>

**`GraphChange`** · `packages/agent-factory/src/wave-graph/goal-batch.ts:11-15` · type · ×2 files · ×7 uses

```ts
export type GraphChange
```

<a id="interface-GoalEdit"></a>

**`GoalEdit`** · `packages/agent-factory/src/wave-graph/goal-batch.ts:18` · type · ×1 files · ×2 uses

```ts
export type GoalEdit
```

One write of a goal's record; `reason` holds the reasons of all its changes, one line.

<a id="interface-batchFaults"></a>

**`batchFaults`** · `packages/agent-factory/src/wave-graph/goal-batch.ts:36-41` · function · ×1 files · ×1 uses

```ts
export function batchFaults(changes: readonly GraphChange[]): string[]
```

Why the batch is malformed whatever the records hold (code `invalid`): empty, a blank or multi-line reason, two changes that contradict each other.

<a id="interface-goalEdits"></a>

**`goalEdits`** · `packages/agent-factory/src/wave-graph/goal-batch.ts:113-122` · function · ×1 files · ×1 uses

```ts
export function goalEdits(specifications: readonly Item[], changes: readonly GraphChange[], planNames: ReadonlyMap<string, string>): { edits: GoalEdit[]; faults: string[] }
```

The edits that lead to the batch's end state, at most one per goal, and every fault by the records (code `refused`), those of `linkFaults` on the end state included. `planNames`: plan name by plan record id.
