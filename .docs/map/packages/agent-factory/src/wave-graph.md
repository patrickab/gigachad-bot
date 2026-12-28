# `packages/agent-factory/src/wave-graph`

Decides, on values alone, how goals of the factory's plans wait for each other through links and why a wave waits.

A link says that one goal of a plan needs the result of another; each goal is built by a wave, a group of tasks that merges as one. What follows from links without looking at git, a store or a process is decided here, so that a change of how goals wait for each other has one place. The areas for waves and plans read the records, find out how far each linked wave is and hand both in; they also write, start and wake what the answers call for. `goal-links.ts` reads and judges the stored lines and says which links still hold back a step, `upstreams.ts` applies that to the linked waves and names them, and `waiting.ts` derives from them what reads waiting or stuck, with the cause as a code, what is waited for and the sentence that says why. `waiting.ts` also holds the shape of that judgement for the work graph, the picture of a brainstorm's plans, waves and tasks, in which it follows what a task waits for too. Apart from that flow, `goal-batch.ts` turns a batch of link changes and moves into record writes, and `links-of-plans.ts` turns older links between whole plans into links of their goals.

## Boundaries

- Imports of the package only its own directory, `base/util.ts` and `answers.ts`; `src/area-order.test.ts` enforces it
- Never imports `src/central-worktree/`, nor the other way round

## Where to change

- What an upstream must have reached before a wave starts, merges or its plan lands: `packages/agent-factory/src/wave-graph/goal-links.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`goal-batch.ts`](wave-graph/goal-batch.ts.md)         | The pure rules of a batch of graph changes (contract graph-batch): which record writes lead to its end state, and why… |
| [`goal-links.ts`](wave-graph/goal-links.ts.md)         | The pure rules of links between goals (contract wave-links): goal A needs the result of goal B. A goal is a… |
| [`links-of-plans.ts`](wave-graph/links-of-plans.ts.md) | The pure rules that turn links between plans, which a plan record's `after` held before links named goals, into links… |
| [`upstreams.ts`](wave-graph/upstreams.ts.md)           | The pure rules of goals and links joined with waves (contract wave-links): which wave of a goal is its current one,… |
| [`waiting.ts`](wave-graph/waiting.ts.md)               | The pure rules of what waits and what is stuck (contracts work-graph and wave-links): how both follow along what a node… |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/base/`](base.md)

## Imported by

- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`upstreamsHolding`](wave-graph/upstreams.ts.md#interface-upstreamsHolding) | function | ×11 | ×17 | The upstreams that still hold back `step`; empty: it may go on. | `packages/agent-factory/src/wave-graph/upstreams.ts:41-44` |
| [`goalLinksOf`](wave-graph/goal-links.ts.md#interface-goalLinksOf) | function | ×6 | ×10 | The links of a stored specification, in stored order, older records included. | `packages/agent-factory/src/wave-graph/goal-links.ts:45-47` |
| [`servesGoals`](wave-graph/upstreams.ts.md#interface-servesGoals) | constant | ×6 | ×13 | Whether the wave's upstreams follow from its goals' links; any other wave names them in `after`. | `packages/agent-factory/src/wave-graph/upstreams.ts:32` |
| [`currentWave`](wave-graph/upstreams.ts.md#interface-currentWave) | function | ×4 | ×5 | The current wave of a goal among `waves`, oldest first: the newest that serves it and is not cancelled, else the newest… | `packages/agent-factory/src/wave-graph/upstreams.ts:35-38` |
| [`upstreamText`](wave-graph/upstreams.ts.md#interface-upstreamText) | function | ×4 | ×4 | How a person reads the upstream: its wave's tag, or the goal without one, its plan, and why it cannot go on by itself. | `packages/agent-factory/src/wave-graph/upstreams.ts:61-70` |
| [`unheld`](wave-graph/waiting.ts.md#interface-unheld) | constant | ×3 | ×12 | The judgement of a node that nothing holds back. | `packages/agent-factory/src/wave-graph/waiting.ts:25` |
| [`GoalLink`](wave-graph/goal-links.ts.md#interface-GoalLink) | type | ×2 | ×4 | One goal another needs; `reason` null when none was given. | `packages/agent-factory/src/wave-graph/goal-links.ts:13` |
| [`GraphChange`](wave-graph/goal-batch.ts.md#interface-GraphChange) | type | ×2 | ×7 |  | `packages/agent-factory/src/wave-graph/goal-batch.ts:11-15` |
| [`LinkChains`](wave-graph/goal-links.ts.md#interface-LinkChains) | type | ×2 | ×2 |  | `packages/agent-factory/src/wave-graph/goal-links.ts:140` |
| [`Upstream`](wave-graph/upstreams.ts.md#interface-Upstream) | type | ×2 | ×5 |  | `packages/agent-factory/src/wave-graph/upstreams.ts:15-20` |
| [`isWaveId`](wave-graph/upstreams.ts.md#interface-isWaveId) | function | ×2 | ×8 |  | `packages/agent-factory/src/wave-graph/upstreams.ts:27-29` |
| [`linksBeyondGoals`](wave-graph/goal-links.ts.md#interface-linksBeyondGoals) | function | ×2 | ×3 | The links of the goals a wave serves to goals beside them: a link among them holds nothing back. | `packages/agent-factory/src/wave-graph/goal-links.ts:67-70` |
| [`linksByGoal`](wave-graph/goal-links.ts.md#interface-linksByGoal) | constant | ×2 | ×3 | The links of every one of `specifications`, by its id. | `packages/agent-factory/src/wave-graph/goal-links.ts:55-56` |
| [`stuckBy`](wave-graph/waiting.ts.md#interface-stuckBy) | constant | ×2 | ×11 |  | `packages/agent-factory/src/wave-graph/waiting.ts:27` |
| [`AwaitedNode`](wave-graph/waiting.ts.md#interface-AwaitedNode) | type | ×1 | ×1 | An obstacle that is a node itself, whose own judgement tells whether it goes on. | `packages/agent-factory/src/wave-graph/waiting.ts:20` |
| [`GoalEdit`](wave-graph/goal-batch.ts.md#interface-GoalEdit) | type | ×1 | ×2 | One write of a goal's record; `reason` holds the reasons of all its changes, one line. | `packages/agent-factory/src/wave-graph/goal-batch.ts:18` |
| [`Judgement`](wave-graph/waiting.ts.md#interface-Judgement) | type | ×1 | ×3 |  | `packages/agent-factory/src/wave-graph/waiting.ts:13` |
| [`Obstacle`](wave-graph/waiting.ts.md#interface-Obstacle) | type | ×1 | ×1 | Something that holds a node back, as `why` names it; `nodeId` null: it is no node of the graph. | `packages/agent-factory/src/wave-graph/waiting.ts:18` |
| [`PlanJudgement`](wave-graph/waiting.ts.md#interface-PlanJudgement) | type | ×1 | ×5 |  | `packages/agent-factory/src/wave-graph/waiting.ts:12` |
| [`UpstreamState`](wave-graph/goal-links.ts.md#interface-UpstreamState) | type | ×1 | ×2 | How far an upstream is, as the caller found it. `held`: the target of the dependent's plan holds its merge. | `packages/agent-factory/src/wave-graph/goal-links.ts:16` |
| [`awaitedUpstream`](wave-graph/waiting.ts.md#interface-awaitedUpstream) | function | ×1 | ×1 | What the upstream holds back with; `nodeIds`: the waves that are nodes. | `packages/agent-factory/src/wave-graph/waiting.ts:74-82` |
| [`batchFaults`](wave-graph/goal-batch.ts.md#interface-batchFaults) | function | ×1 | ×1 | Why the batch is malformed whatever the records hold (code `invalid`): empty, a blank or multi-line reason, two changes… | `packages/agent-factory/src/wave-graph/goal-batch.ts:36-41` |
| [`buildsOnCycle`](wave-graph/goal-links.ts.md#interface-buildsOnCycle) | function | ×1 | ×1 | The first cycle among the goals of one plan along `buildsOn`, as ids; null when there is none. | `packages/agent-factory/src/wave-graph/goal-links.ts:106-124` |
| [`chainsAlong`](wave-graph/goal-links.ts.md#interface-chainsAlong) | function | ×1 | ×1 | What `starts` wait for and what waits for them, each through the whole chain of `upstreamsOf` in its one direction: a… | `packages/agent-factory/src/wave-graph/goal-links.ts:151-157` |
| [`distinctUpstreams`](wave-graph/upstreams.ts.md#interface-distinctUpstreams) | function | ×1 | ×1 | One entry per upstream, however many goals link to it. | `packages/agent-factory/src/wave-graph/upstreams.ts:47-49` |
| [`goalEdits`](wave-graph/goal-batch.ts.md#interface-goalEdits) | function | ×1 | ×1 | The edits that lead to the batch's end state, at most one per goal, and every fault by the records (code `refused`),… | `packages/agent-factory/src/wave-graph/goal-batch.ts:113-122` |
| [`goalsLinkingTo`](wave-graph/goal-links.ts.md#interface-goalsLinkingTo) | function | ×1 | ×1 | The goals beside `goalIds` that link to one of them. | `packages/agent-factory/src/wave-graph/goal-links.ts:73-75` |
| [`goalsLosingUpstream`](wave-graph/goal-links.ts.md#interface-goalsLosingUpstream) | function | ×1 | ×1 | The goals still live that linked to a goal deleted since `goalsBefore`. | `packages/agent-factory/src/wave-graph/goal-links.ts:78-81` |
| [`goalsOf`](wave-graph/links-of-plans.ts.md#interface-goalsOf) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave-graph/links-of-plans.ts:14` |
| [`hasOtherLinksOrPlan`](wave-graph/goal-links.ts.md#interface-hasOtherLinksOrPlan) | function | ×1 | ×1 | Whether a write changed the goal's stored links or its plan; `before` undefined: it added the goal. | `packages/agent-factory/src/wave-graph/goal-links.ts:84-86` |
| [`isLost`](wave-graph/upstreams.ts.md#interface-isLost) | constant | ×1 | ×1 | Whether the upstream was cancelled or deleted: nothing the factory does lets its dependents go on. | `packages/agent-factory/src/wave-graph/upstreams.ts:52` |
| [`judgeDependents`](wave-graph/waiting.ts.md#interface-judgeDependents) | function | ×1 | ×2 | The judgement of each dependent by id, those without one of their own along what they wait for. | `packages/agent-factory/src/wave-graph/waiting.ts:45-66` |
| [`judgeHeldPlan`](wave-graph/waiting.ts.md#interface-judgeHeldPlan) | function | ×1 | ×2 | The judgement of a started plan that the upstreams `holding`, at least one, alone hold back. `why` names those standing… | `packages/agent-factory/src/wave-graph/waiting.ts:99-103` |
| [`linkChains`](wave-graph/goal-links.ts.md#interface-linkChains) | function | ×1 | ×2 | The goals `goalIds` wait for and those waiting for them, as `chainsAlong` reaches them. | `packages/agent-factory/src/wave-graph/goal-links.ts:143-145` |
| [`linkFaults`](wave-graph/goal-links.ts.md#interface-linkFaults) | function | ×1 | ×1 | Every reason why the links of `changedIds` may not stand in this state of all live specification records; empty: they… | `packages/agent-factory/src/wave-graph/goal-links.ts:230-239` |
| [`linkGoalsByLines`](wave-graph/links-of-plans.ts.md#interface-linkGoalsByLines) | function | ×1 | ×2 | Turns `lines` of `plan` one after another; a line that cannot be turned keeps none of the others from it. | `packages/agent-factory/src/wave-graph/links-of-plans.ts:51-60` |
| [`linkOf`](wave-graph/goal-links.ts.md#interface-linkOf) | function | ×1 | ×1 | The link of one stored line. | `packages/agent-factory/src/wave-graph/goal-links.ts:29-33` |
| [`linkedOrder`](wave-graph/goal-links.ts.md#interface-linkedOrder) | function | ×1 | ×1 | The specifications of the plan `planName` among all live `specifications`, in topological order of their links:… | `packages/agent-factory/src/wave-graph/goal-links.ts:89-103` |
| [`linksOfGoals`](wave-graph/goal-links.ts.md#interface-linksOfGoals) | function | ×1 | ×1 | The links of the goals `goalIds`, in stored order, one per upstream. | `packages/agent-factory/src/wave-graph/goal-links.ts:59-64` |
| [`lostUpstreamText`](wave-graph/waiting.ts.md#interface-lostUpstreamText) | function | ×1 | ×1 | What the supervisor of `wave` is told of a lost upstream. It names the upstream wave by its id too: a second wave of… | `packages/agent-factory/src/wave-graph/waiting.ts:113-118` |
| [`planLinkLines`](wave-graph/links-of-plans.ts.md#interface-planLinkLines) | constant | ×1 | ×4 |  | `packages/agent-factory/src/wave-graph/links-of-plans.ts:13` |
| [`rootUpstreams`](wave-graph/waiting.ts.md#interface-rootUpstreams) | function | ×1 | ×1 | Of the upstreams that hold back the steps of the plan `planName`, those it waits for in the end: a wave or goal of the… | `packages/agent-factory/src/wave-graph/waiting.ts:88-93` |
| [`waveWaitText`](wave-graph/waiting.ts.md#interface-waveWaitText) | function | ×1 | ×1 | Why a wave waits whose next step, its start or its merge, the upstreams `holding` hold back, as a sentence; null… | `packages/agent-factory/src/wave-graph/waiting.ts:106-110` |

**`upstreamsHolding`** · `packages/agent-factory/src/wave-graph/upstreams.ts:41-44` · function · ×11 files · ×17 uses

```ts
export function upstreamsHolding<Wave extends UpstreamWave>(step: LinkStep, upstreams: readonly Upstream<Wave>[]): Upstream<Wave>[]
```

The upstreams that still hold back `step`; empty: it may go on.

**`goalLinksOf`** · `packages/agent-factory/src/wave-graph/goal-links.ts:45-47` · function · ×6 files · ×10 uses

```ts
export function goalLinksOf(specification: Item, specifications: readonly Item[]): GoalLink[]
```

The links of a stored specification, in stored order, older records included.

**`servesGoals`** · `packages/agent-factory/src/wave-graph/upstreams.ts:32` · constant · ×6 files · ×13 uses

```ts
export const servesGoals
```

Whether the wave's upstreams follow from its goals' links; any other wave names them in `after`.

**`currentWave`** · `packages/agent-factory/src/wave-graph/upstreams.ts:35-38` · function · ×4 files · ×5 uses

```ts
export function currentWave<Wave extends ServingWave & { stage: WaveStage }>(goalId: string, waves: readonly Wave[]): Wave | undefined
```

The current wave of a goal among `waves`, oldest first: the newest that serves it and is not cancelled, else the newest cancelled one.

**`upstreamText`** · `packages/agent-factory/src/wave-graph/upstreams.ts:61-70` · function · ×4 files · ×4 uses

```ts
export function upstreamText({ link, wave, planName, state }: Upstream): string
```

How a person reads the upstream: its wave's tag, or the goal without one, its plan, and why it cannot go on by itself.

**`unheld`** · `packages/agent-factory/src/wave-graph/waiting.ts:25` · constant · ×3 files · ×12 uses

```ts
export const unheld
```

The judgement of a node that nothing holds back.

**`GoalLink`** · `packages/agent-factory/src/wave-graph/goal-links.ts:13` · type · ×2 files · ×4 uses

```ts
export type GoalLink
```

One goal another needs; `reason` null when none was given.

**`GraphChange`** · `packages/agent-factory/src/wave-graph/goal-batch.ts:11-15` · type · ×2 files · ×7 uses

```ts
export type GraphChange
```

**`LinkChains`** · `packages/agent-factory/src/wave-graph/goal-links.ts:140` · type · ×2 files · ×2 uses

```ts
export type LinkChains
```

**`Upstream`** · `packages/agent-factory/src/wave-graph/upstreams.ts:15-20` · type · ×2 files · ×5 uses

```ts
export type Upstream<Wave extends UpstreamWave = UpstreamWave>
```

**`isWaveId`** · `packages/agent-factory/src/wave-graph/upstreams.ts:27-29` · function · ×2 files · ×8 uses

```ts
export function isWaveId(id: string): boolean
```

**`linksBeyondGoals`** · `packages/agent-factory/src/wave-graph/goal-links.ts:67-70` · function · ×2 files · ×3 uses

```ts
export function linksBeyondGoals(goalIds: readonly string[], specifications: readonly Item[]): GoalLink[]
```

The links of the goals a wave serves to goals beside them: a link among them holds nothing back.

**`linksByGoal`** · `packages/agent-factory/src/wave-graph/goal-links.ts:55-56` · constant · ×2 files · ×3 uses

```ts
export const linksByGoal
```

The links of every one of `specifications`, by its id.

**`stuckBy`** · `packages/agent-factory/src/wave-graph/waiting.ts:27` · constant · ×2 files · ×11 uses

```ts
export const stuckBy
```

**`AwaitedNode`** · `packages/agent-factory/src/wave-graph/waiting.ts:20` · type · ×1 files · ×1 uses

```ts
export type AwaitedNode
```

An obstacle that is a node itself, whose own judgement tells whether it goes on.

**`GoalEdit`** · `packages/agent-factory/src/wave-graph/goal-batch.ts:18` · type · ×1 files · ×2 uses

```ts
export type GoalEdit
```

One write of a goal's record; `reason` holds the reasons of all its changes, one line.

**`Judgement`** · `packages/agent-factory/src/wave-graph/waiting.ts:13` · type · ×1 files · ×3 uses

```ts
export type Judgement
```

**`Obstacle`** · `packages/agent-factory/src/wave-graph/waiting.ts:18` · type · ×1 files · ×1 uses

```ts
export type Obstacle
```

Something that holds a node back, as `why` names it; `nodeId` null: it is no node of the graph.

**`PlanJudgement`** · `packages/agent-factory/src/wave-graph/waiting.ts:12` · type · ×1 files · ×5 uses

```ts
export type PlanJudgement
```

**`UpstreamState`** · `packages/agent-factory/src/wave-graph/goal-links.ts:16` · type · ×1 files · ×2 uses

```ts
export type UpstreamState
```

How far an upstream is, as the caller found it. `held`: the target of the dependent's plan holds its merge.

**`awaitedUpstream`** · `packages/agent-factory/src/wave-graph/waiting.ts:74-82` · function · ×1 files · ×1 uses

```ts
export function awaitedUpstream(upstream: Upstream, nodeIds: ReadonlySet<string>): AwaitedNode | Obstacle
```

What the upstream holds back with; `nodeIds`: the waves that are nodes.

**`batchFaults`** · `packages/agent-factory/src/wave-graph/goal-batch.ts:36-41` · function · ×1 files · ×1 uses

```ts
export function batchFaults(changes: readonly GraphChange[]): string[]
```

Why the batch is malformed whatever the records hold (code `invalid`): empty, a blank or multi-line reason, two changes that contradict each other.

**`buildsOnCycle`** · `packages/agent-factory/src/wave-graph/goal-links.ts:106-124` · function · ×1 files · ×1 uses

```ts
export function buildsOnCycle(goals: readonly { id: string; buildsOn: readonly string[] }[]): string[] | null
```

The first cycle among the goals of one plan along `buildsOn`, as ids; null when there is none.

**`chainsAlong`** · `packages/agent-factory/src/wave-graph/goal-links.ts:151-157` · function · ×1 files · ×1 uses

```ts
export function chainsAlong(upstreamsOf: ReadonlyMap<string, string[]>, starts: readonly string[]): LinkChains
```

What `starts` wait for and what waits for them, each through the whole chain of `upstreamsOf` in its one direction: a
dependent of an upstream is in neither.

**`distinctUpstreams`** · `packages/agent-factory/src/wave-graph/upstreams.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function distinctUpstreams<Wave extends UpstreamWave>(upstreams: readonly Upstream<Wave>[]): Upstream<Wave>[]
```

One entry per upstream, however many goals link to it.

**`goalEdits`** · `packages/agent-factory/src/wave-graph/goal-batch.ts:113-122` · function · ×1 files · ×1 uses

```ts
export function goalEdits(specifications: readonly Item[], changes: readonly GraphChange[], planNames: ReadonlyMap<string, string>): { edits: GoalEdit[]; faults: string[] }
```

The edits that lead to the batch's end state, at most one per goal, and every fault by the records (code `refused`), those of `linkFaults` on the end state included. `planNames`: plan name by plan record id.

**`goalsLinkingTo`** · `packages/agent-factory/src/wave-graph/goal-links.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function goalsLinkingTo(goalIds: ReadonlySet<string>, specifications: readonly Item[]): Item[]
```

The goals beside `goalIds` that link to one of them.

**`goalsLosingUpstream`** · `packages/agent-factory/src/wave-graph/goal-links.ts:78-81` · function · ×1 files · ×1 uses

```ts
export function goalsLosingUpstream(goalsBefore: readonly Item[], goals: readonly Item[]): Item[]
```

The goals still live that linked to a goal deleted since `goalsBefore`.

**`goalsOf`** · `packages/agent-factory/src/wave-graph/links-of-plans.ts:14` · constant · ×1 files · ×1 uses

```ts
export const goalsOf
```

**`hasOtherLinksOrPlan`** · `packages/agent-factory/src/wave-graph/goal-links.ts:84-86` · function · ×1 files · ×1 uses

```ts
export function hasOtherLinksOrPlan(before: Item | undefined, after: Item): boolean
```

Whether a write changed the goal's stored links or its plan; `before` undefined: it added the goal.

**`isLost`** · `packages/agent-factory/src/wave-graph/upstreams.ts:52` · constant · ×1 files · ×1 uses

```ts
export const isLost
```

Whether the upstream was cancelled or deleted: nothing the factory does lets its dependents go on.

**`judgeDependents`** · `packages/agent-factory/src/wave-graph/waiting.ts:45-66` · function · ×1 files · ×2 uses

```ts
export function judgeDependents(dependents: readonly Dependent[]): Map<string, Judgement>
```

The judgement of each dependent by id, those without one of their own along what they wait for.

**`judgeHeldPlan`** · `packages/agent-factory/src/wave-graph/waiting.ts:99-103` · function · ×1 files · ×2 uses

```ts
export function judgeHeldPlan(holding: readonly Upstream[]): PlanJudgement
```

The judgement of a started plan that the upstreams `holding`, at least one, alone hold back. `why` names those standing
still alone, `waitsFor` the waves of all, also ones that are no node of the graph.

**`linkChains`** · `packages/agent-factory/src/wave-graph/goal-links.ts:143-145` · function · ×1 files · ×2 uses

```ts
export function linkChains(specifications: readonly Item[], goalIds: readonly string[]): LinkChains
```

The goals `goalIds` wait for and those waiting for them, as `chainsAlong` reaches them.

**`linkFaults`** · `packages/agent-factory/src/wave-graph/goal-links.ts:230-239` · function · ×1 files · ×1 uses

```ts
export function linkFaults(specifications: readonly Item[], changedIds: ReadonlySet<string>): string[]
```

Every reason why the links of `changedIds` may not stand in this state of all live specification records; empty: they may.
Judges only what involves a changed goal, so that an old fault elsewhere refuses nothing.

**`linkGoalsByLines`** · `packages/agent-factory/src/wave-graph/links-of-plans.ts:51-60` · function · ×1 files · ×2 uses

```ts
export function linkGoalsByLines(plan: Item, lines: readonly string[], plans: readonly Item[], specifications: readonly Item[]): { specifications: readonly Item[]; left: LeftLine[] }
```

Turns `lines` of `plan` one after another; a line that cannot be turned keeps none of the others from it.

**`linkOf`** · `packages/agent-factory/src/wave-graph/goal-links.ts:29-33` · function · ×1 files · ×1 uses

```ts
export function linkOf(line: string): GoalLink
```

The link of one stored line.

**`linkedOrder`** · `packages/agent-factory/src/wave-graph/goal-links.ts:89-103` · function · ×1 files · ×1 uses

```ts
export function linkedOrder(planName: string, specifications: readonly Item[]): Item[]
```

The specifications of the plan `planName` among all live `specifications`, in topological order of their links: built-on first, ties in the given order.

**`linksOfGoals`** · `packages/agent-factory/src/wave-graph/goal-links.ts:59-64` · function · ×1 files · ×1 uses

```ts
export function linksOfGoals(goalIds: ReadonlySet<string>, specifications: readonly Item[]): GoalLink[]
```

The links of the goals `goalIds`, in stored order, one per upstream.

**`lostUpstreamText`** · `packages/agent-factory/src/wave-graph/waiting.ts:113-118` · function · ×1 files · ×1 uses

```ts
export function lostUpstreamText(wave: { tag: string; specifications?: readonly string[] }, upstream: Upstream): string
```

What the supervisor of `wave` is told of a lost upstream. It names the upstream wave by its id too: a second wave of the goal that is cancelled is told again.

**`planLinkLines`** · `packages/agent-factory/src/wave-graph/links-of-plans.ts:13` · constant · ×1 files · ×4 uses

```ts
export const planLinkLines
```

**`rootUpstreams`** · `packages/agent-factory/src/wave-graph/waiting.ts:88-93` · function · ×1 files · ×1 uses

```ts
export function rootUpstreams<Wave extends UpstreamWave>(planName: string, holding: readonly Upstream<Wave>[]): Upstream<Wave>[]
```

Of the upstreams that hold back the steps of the plan `planName`, those it waits for in the end: a wave or goal of the
plan itself that goes on by itself is held back too, by what is named beside it. All when there is no other.

**`waveWaitText`** · `packages/agent-factory/src/wave-graph/waiting.ts:106-110` · function · ×1 files · ×1 uses

```ts
export function waveWaitText(step: "start" | "merge", holding: readonly Upstream[]): string | null
```

Why a wave waits whose next step, its start or its merge, the upstreams `holding` hold back, as a sentence; null without any.
