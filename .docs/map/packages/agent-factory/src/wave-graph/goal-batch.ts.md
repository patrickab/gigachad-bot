# `packages/agent-factory/src/wave-graph/goal-batch.ts`

The pure rules of a batch of graph changes (contract graph-batch): which record writes lead to its end state, and why…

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
