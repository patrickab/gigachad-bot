# `packages/agent-factory/src/plan/plan-standing.ts`

Decides where each plan stands: draft, parked, waiting, ready, running, landed, cancelled or stuck, and why

The start of plans, the notes to sessions and the answers shown to people all need the same judgement of a plan, so it is made in this one place. It combines the plan's approval, the links of its goals, its waves and their standstills, its landings and its architect's turns, over all repositories the plan touches.

Consumes:
- The brainstorm's plan and specification records
- The waves of every store the plan records name, read beforehand by the caller
- Each store's recorded landing or failed landing, and the log and runner lock of its architect, the agent that writes the contracts between the specifications
- Whether the repository folder of a store still to land exists
- The same checks that refuse an approved plan's start
- How far the upstreams of its goals and open waves are (`wave-links.ts`)
- Whether an open wave stands still: its task states, and its full look once they show a standstill

Provides:
- The standing of every plan of a brainstorm, with the plans its goals link to and whether each still holds back its landing
- For a waiting or stuck plan a sentence, a cause as code and the ids of the waves it waits for, also of waves that are no node of the brainstorm's work graph
- Whether a goal without a wave may get one now, and whether a plan ever landed
- A plan's coarse status for the relation graph, from its stores, their waves and its specifications
- The failed landing of a plan that no later wave end made obsolete

Invariants:
- Writes nothing
- A plan has started once its record names a store; no link keeps an approved one from being ready
- A started plan held back by links alone must read running again as soon as one of its steps may go on: the due plans' sweep lands and declares only for a running one
- A store that never landed and has no wave and no specification of the plan is not waited for, as in the landing; a plan none of whose stores landed never reads landed by this

Facts:
- A plan reads cancelled only when every store has waves, has not landed, has no open conflict fix wave, and all its other waves were cancelled; an ended conflict fix wave does not count, even a merged one
- An unapproved plan reads parked when its record says `parked: yes`, else draft
- A link to another plan is fulfilled once none of its goals holds back the landing; of a landed plan every link is, and no wave is looked at
- A store still to land whose repository folder is gone makes the plan stuck even while a wave is open or an architect works
- Any other obstacle of a started plan is hidden while a wave is open, an architect's runner lives, or an asked-for architect has not begun its first turn; a failed turn or one whose runner died hides nothing
- A store without waves whose architect was cut off reads running until as many turns in a row were cut off as allowed, then stuck: until then the due plans' sweep starts it again
- A specification whose repository no longer resolves is matched to its store by the folder name of its recorded path, so judging does not throw
- A failed landing counts only while no wave of the plan ended after it, since a later end lands the plan again
- A started plan is judged only when nothing of it may go on: stuck with the reasons of its waves that stand still or are blocked, which take precedence over links; else waiting when links hold it back, or stuck when such an upstream was cancelled, deleted or has a blocked wave
- A blocked wave the orchestrator is still to rule on, and a standstill it is still to be told of, count as at work: the plan reads running
- The full look of a wave is too dear for every one at work, so it is made only for a wave whose task states already show a standstill
- A wave waits for its merge while it is built, none of its tasks is open and it stands at building or orchestrating: its review starts only once its upstreams merged
- A specification without any wave does not by itself make a plan stuck
- A link to a deleted goal is named in `why` but in no listed link
- Judging runs git for a plan that may start, for a plan not landed whose goals have links, once per repository the records name for goal checks, and per specification for a plan with an unlanded store without waves

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave-graph/waiting.ts`](../wave-graph/waiting.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](../wave/wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/graph.ts`](graph.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-links.ts`](plan-links.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](work-graph.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanStanding`](#interface-PlanStanding) | type | ×5 | ×6 | `why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: the live plans its goals link to.… | `packages/agent-factory/src/plan/plan-standing.ts:53` |
| [`planStoreWaves`](#interface-planStoreWaves) | function | ×5 | ×5 | The waves of every store the plan records of `look` name, whatever their age or stage, by store; their events are not… | `packages/agent-factory/src/plan/plan-standing.ts:65-67` |
| [`planStandings`](#interface-planStandings) | function | ×4 | ×4 | The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of every… | `packages/agent-factory/src/plan/plan-standing.ts:306-359` |
| [`planStatusOf`](#interface-planStatusOf) | function | ×3 | ×3 | The status of `plan` in the relation graph, its stores each with their waves in `wavesOfStore`. | `packages/agent-factory/src/plan/plan-standing.ts:125-136` |
| [`hasDeclarableGoal`](#interface-hasDeclarableGoal) | function | ×1 | ×1 | Whether a goal of the started plan may get the wave it lacks now: its store needs no architect turn and nothing in… | `packages/agent-factory/src/plan/plan-standing.ts:281-288` |
| [`hasEverLanded`](#interface-hasEverLanded) | function | ×1 | ×1 | Whether the work of the plan `record` landed once, also when a later wave reopened it. | `packages/agent-factory/src/plan/plan-standing.ts:110-116` |
| [`recordedReposOnce`](#interface-recordedReposOnce) | function | ×1 | ×1 | `recordedRepo` that asks git once per repository the records name. | `packages/agent-factory/src/plan/plan-standing.ts:83-91` |
| [`standingLandingFailure`](#interface-standingLandingFailure) | function | ×1 | ×1 | The failed landing no later wave end made obsolete; undefined when there is none. | `packages/agent-factory/src/plan/plan-standing.ts:139-142` |

<a id="interface-PlanStanding"></a>

**`PlanStanding`** · `packages/agent-factory/src/plan/plan-standing.ts:53` · type · ×5 files · ×6 uses

```ts
export type PlanStanding
```

`why`: what a `stuck` plan needs or a `waiting` one waits for, else null. `after`: the live plans its goals link to.
`waitsFor`: the waves it waits for, also those of stores no plan record of the brainstorm names.

<a id="interface-planStoreWaves"></a>

**`planStoreWaves`** · `packages/agent-factory/src/plan/plan-standing.ts:65-67` · function · ×5 files · ×5 uses

```ts
export async function planStoreWaves(look: BrainstormLook): Promise<Map<string, FoldedWave[]>>
```

The waves of every store the plan records of `look` name, whatever their age or stage, by store; their events are not read.

<a id="interface-planStandings"></a>

**`planStandings`** · `packages/agent-factory/src/plan/plan-standing.ts:306-359` · function · ×4 files · ×4 uses

```ts
export async function planStandings(brainstorm: Brainstorm, look: BrainstormLook, wavesOfStore: WavesOfStore): Promise<Map<string, PlanStanding>>
```

The standing of every plan record of `look`, by record id in brainstorm order; `wavesOfStore` holds the waves of
every store the records name (`planStoreWaves`).

<a id="interface-planStatusOf"></a>

**`planStatusOf`** · `packages/agent-factory/src/plan/plan-standing.ts:125-136` · function · ×3 files · ×3 uses

```ts
export async function planStatusOf(brainstorm: Brainstorm, plan: PlanParts, wavesOfStore: WavesOfStore): Promise<PlanStatus>
```

The status of `plan` in the relation graph, its stores each with their waves in `wavesOfStore`.

<a id="interface-hasDeclarableGoal"></a>

**`hasDeclarableGoal`** · `packages/agent-factory/src/plan/plan-standing.ts:281-288` · function · ×1 files · ×1 uses

```ts
export async function hasDeclarableGoal(brainstorm: Brainstorm, look: BrainstormLook, record: Item, wavesOfStore: WavesOfStore): Promise<boolean>
```

Whether a goal of the started plan may get the wave it lacks now: its store needs no architect turn and nothing in another repository holds it back.

<a id="interface-hasEverLanded"></a>

**`hasEverLanded`** · `packages/agent-factory/src/plan/plan-standing.ts:110-116` · function · ×1 files · ×1 uses

```ts
export async function hasEverLanded(brainstorm: Brainstorm, record: Item, specifications: readonly Item[]): Promise<boolean>
```

Whether the work of the plan `record` landed once, also when a later wave reopened it.

<a id="interface-recordedReposOnce"></a>

**`recordedReposOnce`** · `packages/agent-factory/src/plan/plan-standing.ts:83-91` · function · ×1 files · ×1 uses

```ts
export function recordedReposOnce(brainstorm: Brainstorm): RecordedRepo
```

`recordedRepo` that asks git once per repository the records name.

<a id="interface-standingLandingFailure"></a>

**`standingLandingFailure`** · `packages/agent-factory/src/plan/plan-standing.ts:139-142` · function · ×1 files · ×1 uses

```ts
export function standingLandingFailure(states: readonly (PlanState | null)[], waves: FoldedWave[]): PlanState["landingFailure"] | undefined
```

The failed landing no later wave end made obsolete; undefined when there is none.
