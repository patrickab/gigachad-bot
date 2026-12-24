# `packages/agent-factory/src/plan/plan-standing.ts`

The standing of a brainstorm's plans: whether each is a draft, waits, may start, runs, landed, was cancelled or is…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-links.ts`](plan-links.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](work-graph.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanStanding`](#interface-PlanStanding) | type | ×4 | ×5 | `why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: its links to live plans. | `packages/agent-factory/src/plan/plan-standing.ts:30` |
| [`planStandings`](#interface-planStandings) | function | ×4 | ×4 | The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of every… | `packages/agent-factory/src/plan/plan-standing.ts:105-161` |
| [`planStoreWaves`](#interface-planStoreWaves) | function | ×4 | ×4 | The waves of every store the plan records of `look` name, whatever their age or stage, by store. | `packages/agent-factory/src/plan/plan-standing.ts:37-40` |
| [`planStatusOf`](#interface-planStatusOf) | function | ×1 | ×1 | A plan's status from its `stores`, each with its waves in `wavesOfStore`. | `packages/agent-factory/src/plan/plan-standing.ts:43-52` |

<a id="interface-PlanStanding"></a>

**`PlanStanding`** · `packages/agent-factory/src/plan/plan-standing.ts:30` · type · ×4 files · ×5 uses

```ts
export type PlanStanding
```

`why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: its links to live plans.

<a id="interface-planStandings"></a>

**`planStandings`** · `packages/agent-factory/src/plan/plan-standing.ts:105-161` · function · ×4 files · ×4 uses

```ts
export async function planStandings(brainstorm: Brainstorm, look: BrainstormLook, wavesOfStore: WavesOfStore): Promise<Map<string, PlanStanding>>
```

The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of
every store the records name (`planStoreWaves`).

<a id="interface-planStoreWaves"></a>

**`planStoreWaves`** · `packages/agent-factory/src/plan/plan-standing.ts:37-40` · function · ×4 files · ×4 uses

```ts
export async function planStoreWaves(look: BrainstormLook): Promise<Map<string, WaveFile[]>>
```

The waves of every store the plan records of `look` name, whatever their age or stage, by store.

<a id="interface-planStatusOf"></a>

**`planStatusOf`** · `packages/agent-factory/src/plan/plan-standing.ts:43-52` · function · ×1 files · ×1 uses

```ts
export async function planStatusOf(stores: readonly string[], wavesOfStore: WavesOfStore): Promise<PlanStatus>
```

A plan's status from its `stores`, each with its waves in `wavesOfStore`.
