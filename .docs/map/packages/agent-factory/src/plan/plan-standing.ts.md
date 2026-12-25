# `packages/agent-factory/src/plan/plan-standing.ts`

Decides where each plan stands: draft, parked, waiting, ready, running, landed, cancelled or stuck, and why

The start of plans, the notes to sessions and the answers shown to people all need the same judgement of a plan, so it is made in this one place. It combines the plan's approval, its links to other plans, its waves, its landings and its architect's turns, over all repositories the plan touches.

Consumes:
- The brainstorm's plan and specification records
- The waves of every store the plan records name, read beforehand by the caller
- Each store's recorded landing or failed landing, and the log and runner lock of its architect, the agent that writes the contracts between the specifications
- Whether the repository folder of a store still to land exists
- The same checks that refuse an approved plan's start

Provides:
- The standing of every plan of a brainstorm, with its links and whether each is fulfilled
- A plan's coarse status for the relation graph, from its stores, their waves and its specifications
- The failed landing of a plan that no later wave end made obsolete

Invariants:
- Writes nothing
- A plan has started once its record names a store; from then on its links no longer decide its state
- Plan links form no loop: with one, the standings would wait for each other and never settle
- A store that never landed and has no wave and no specification of the plan is not waited for, as in the landing; a plan none of whose stores landed never reads landed by this

Facts:
- An unapproved plan reads parked when its record says `parked: yes`, else draft; a plan waiting for a parked one names it as parked
- A link is fulfilled once every store of the linked plan, leftover ones aside, recorded a landing, also when a later wave reopened that plan; the plan's own `done` needs no wave declared since
- A store still to land whose repository folder is gone makes the plan stuck even while a wave is open or an architect works
- Any other obstacle of a started plan is hidden while a wave is open, an architect's runner lives, or an asked-for architect has not begun its first turn; a failed turn or one whose runner died hides nothing
- A store without waves whose architect was cut off reads running until as many turns in a row were cut off as allowed, then stuck: until then the due plans' sweep starts it again
- A specification whose repository no longer resolves is matched to its store by the folder name of its recorded path, so judging does not throw
- A failed landing counts only while no wave of the plan ended after it, since a later end lands the plan again
- A specification without any wave does not make a plan stuck: its wave may still be declared after another landing
- A link to a deleted plan makes an approved plan stuck and is missing from the listed links
- Judging runs git for a plan that may start, and per specification for a plan with an unlanded store without waves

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
| [`PlanStanding`](#interface-PlanStanding) | type | ×5 | ×6 | `why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: its links to live plans. | `packages/agent-factory/src/plan/plan-standing.ts:39` |
| [`planStandings`](#interface-planStandings) | function | ×4 | ×4 | The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of every… | `packages/agent-factory/src/plan/plan-standing.ts:167-231` |
| [`planStoreWaves`](#interface-planStoreWaves) | function | ×4 | ×4 | The waves of every store the plan records of `look` name, whatever their age or stage, by store. | `packages/agent-factory/src/plan/plan-standing.ts:48-51` |
| [`planStatusOf`](#interface-planStatusOf) | function | ×1 | ×1 | The status of `plan` in the relation graph, its stores each with their waves in `wavesOfStore`. | `packages/agent-factory/src/plan/plan-standing.ts:83-93` |
| [`standingLandingFailure`](#interface-standingLandingFailure) | function | ×1 | ×1 | The failed landing no later wave end made obsolete; undefined when there is none. | `packages/agent-factory/src/plan/plan-standing.ts:96-99` |

<a id="interface-PlanStanding"></a>

**`PlanStanding`** · `packages/agent-factory/src/plan/plan-standing.ts:39` · type · ×5 files · ×6 uses

```ts
export type PlanStanding
```

`why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: its links to live plans.

<a id="interface-planStandings"></a>

**`planStandings`** · `packages/agent-factory/src/plan/plan-standing.ts:167-231` · function · ×4 files · ×4 uses

```ts
export async function planStandings(brainstorm: Brainstorm, look: BrainstormLook, wavesOfStore: WavesOfStore): Promise<Map<string, PlanStanding>>
```

The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of
every store the records name (`planStoreWaves`).

<a id="interface-planStoreWaves"></a>

**`planStoreWaves`** · `packages/agent-factory/src/plan/plan-standing.ts:48-51` · function · ×4 files · ×4 uses

```ts
export async function planStoreWaves(look: BrainstormLook): Promise<Map<string, WaveFile[]>>
```

The waves of every store the plan records of `look` name, whatever their age or stage, by store.

<a id="interface-planStatusOf"></a>

**`planStatusOf`** · `packages/agent-factory/src/plan/plan-standing.ts:83-93` · function · ×1 files · ×1 uses

```ts
export async function planStatusOf(brainstorm: Brainstorm, plan: PlanParts, wavesOfStore: WavesOfStore): Promise<PlanStatus>
```

The status of `plan` in the relation graph, its stores each with their waves in `wavesOfStore`.

<a id="interface-standingLandingFailure"></a>

**`standingLandingFailure`** · `packages/agent-factory/src/plan/plan-standing.ts:96-99` · function · ×1 files · ×1 uses

```ts
export function standingLandingFailure(states: readonly (PlanState | null)[], waves: WaveFile[]): PlanState["landingFailure"] | undefined
```

The failed landing no later wave end made obsolete; undefined when there is none.
