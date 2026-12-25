# `packages/agent-factory/src/plan/plan-standing.ts`

Decides where each plan stands: draft, waiting, ready, running, landed, cancelled or stuck, and why

The start of plans, the notes to sessions and the answers shown to people all need the same judgement of a plan, so it is made in this one place. It combines the plan's approval, its links to other plans, its waves, its landings and its architect's turns, over all repositories the plan touches.

Consumes:
- The brainstorm's plan and specification records
- The waves of every store the plan records name, read beforehand by the caller
- Each store's recorded landing or failed landing, and the log of its architect, the agent that writes the contracts between its specifications
- The same checks that refuse an approved plan's start

Provides:
- The standing of every plan of a brainstorm, with its links and whether each is fulfilled
- A plan's coarse status from its stores and their waves

Invariants:
- Writes nothing
- A plan has started once its record names a store; from then on its links no longer decide its state
- Plan links form no loop: with one, the standings would wait for each other and never settle

Facts:
- A link is fulfilled once every store of the linked plan recorded a landing, also when a later wave reopened that plan; the plan's own `done` needs no wave declared since
- A failed landing counts only while no wave of the plan ended after it, since a later end lands the plan again
- A specification without any wave does not make a plan stuck: its wave may still be declared after another landing
- A store without waves whose latest architect turn failed makes the plan stuck, unless another wave of the plan is open
- A link to a deleted plan makes an approved plan stuck and is missing from the listed links
- Judging a plan that may start checks its repositories with git, not only the records

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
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
| [`PlanStanding`](#interface-PlanStanding) | type | ×4 | ×5 | `why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: its links to live plans. | `packages/agent-factory/src/plan/plan-standing.ts:38` |
| [`planStandings`](#interface-planStandings) | function | ×4 | ×4 | The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of every… | `packages/agent-factory/src/plan/plan-standing.ts:164-227` |
| [`planStoreWaves`](#interface-planStoreWaves) | function | ×4 | ×4 | The waves of every store the plan records of `look` name, whatever their age or stage, by store. | `packages/agent-factory/src/plan/plan-standing.ts:47-50` |
| [`planStatusOf`](#interface-planStatusOf) | function | ×1 | ×1 | The status of `plan` in the relation graph, its stores each with their waves in `wavesOfStore`. | `packages/agent-factory/src/plan/plan-standing.ts:82-92` |

<a id="interface-PlanStanding"></a>

**`PlanStanding`** · `packages/agent-factory/src/plan/plan-standing.ts:38` · type · ×4 files · ×5 uses

```ts
export type PlanStanding
```

`why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: its links to live plans.

<a id="interface-planStandings"></a>

**`planStandings`** · `packages/agent-factory/src/plan/plan-standing.ts:164-227` · function · ×4 files · ×4 uses

```ts
export async function planStandings(brainstorm: Brainstorm, look: BrainstormLook, wavesOfStore: WavesOfStore): Promise<Map<string, PlanStanding>>
```

The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of
every store the records name (`planStoreWaves`).

<a id="interface-planStoreWaves"></a>

**`planStoreWaves`** · `packages/agent-factory/src/plan/plan-standing.ts:47-50` · function · ×4 files · ×4 uses

```ts
export async function planStoreWaves(look: BrainstormLook): Promise<Map<string, WaveFile[]>>
```

The waves of every store the plan records of `look` name, whatever their age or stage, by store.

<a id="interface-planStatusOf"></a>

**`planStatusOf`** · `packages/agent-factory/src/plan/plan-standing.ts:82-92` · function · ×1 files · ×1 uses

```ts
export async function planStatusOf(brainstorm: Brainstorm, plan: PlanParts, wavesOfStore: WavesOfStore): Promise<PlanStatus>
```

The status of `plan` in the relation graph, its stores each with their waves in `wavesOfStore`.
