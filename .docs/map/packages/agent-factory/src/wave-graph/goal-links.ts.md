# `packages/agent-factory/src/wave-graph/goal-links.ts`

Rules of the "goal A needs goal B" links: reading them, refusing loops and saying which ones still hold work back.

A goal is a specification record of a plan's brainstorm, and its field `after` stores one link per line, `<id>` or `<id>: <reason>`. The rules work on values alone (no store, no git): callers hand in the live records and how far each upstream is.

Consumes:
- Specification records with their `after`, `from` and `plan_name` fields
- How far each linked upstream is and whether it lies in the dependent's repository and plan, as the caller found it

Provides:
- A record without `after` has as links the specifications of its own plan that its `from` names; an empty stored list means no links
- Link faults (malformed, repeated, self or unknown links, loops of goals, loops of plans) only where a changed goal is involved, so an old fault elsewhere refuses nothing
- Which links hold back a step: a start in the same repository passes once the upstream is built, merged or held; a land across plans of one repository passes only on held; every other case needs merged or held
- The plan's goals in the order of their links, rejecting `invalid` on a cycle
- Generic walks along a graph: chains up and down, a path between two nodes, the first loop

Facts:
- Reading the links of a record with a malformed line throws `invalid`; the fault check reads the raw lines and reports it instead
- An upstream linked by several goals is listed once, with the first link's reason

## Directory

- [`packages/agent-factory/src/wave-graph/`](../wave-graph.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/notify/architect-report.ts`](../notify/architect-report.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](../plan/graph.ts.md)
- [`packages/agent-factory/src/plan/link-changes.ts`](../plan/link-changes.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](../plan/message-kinds.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](../plan/work-graph.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-batch.ts`](goal-batch.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](upstreams.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`goalLinksOf`](#interface-goalLinksOf) | function | ×7 | ×14 | The links of a stored specification, in stored order, older records included. | `packages/agent-factory/src/wave-graph/goal-links.ts:45-47` |
| [`GoalLink`](#interface-GoalLink) | type | ×3 | ×5 | One goal another needs; `reason` null when none was given. | `packages/agent-factory/src/wave-graph/goal-links.ts:13` |
| [`LinkChains`](#interface-LinkChains) | type | ×2 | ×2 |  | `packages/agent-factory/src/wave-graph/goal-links.ts:119` |
| [`UpstreamState`](#interface-UpstreamState) | type | ×2 | ×3 | How far an upstream is, as the caller found it. `held`: the target of the dependent's plan holds its merge. | `packages/agent-factory/src/wave-graph/goal-links.ts:16` |
| [`linkFaults`](#interface-linkFaults) | function | ×2 | ×2 | Every reason why the links of `changedIds` may not stand in this state of all live specification records; empty: they… | `packages/agent-factory/src/wave-graph/goal-links.ts:224-234` |
| [`linksBeyondGoals`](#interface-linksBeyondGoals) | function | ×2 | ×3 | The links of the goals a wave serves to goals beside them: a link among them holds nothing back. | `packages/agent-factory/src/wave-graph/goal-links.ts:67-70` |
| [`linksByGoal`](#interface-linksByGoal) | constant | ×2 | ×3 | The links of every one of `specifications`, by its id. | `packages/agent-factory/src/wave-graph/goal-links.ts:55-56` |
| [`LinkStep`](#interface-LinkStep) | type | ×1 | ×1 |  | `packages/agent-factory/src/wave-graph/goal-links.ts:17` |
| [`UpstreamLink`](#interface-UpstreamLink) | type | ×1 | ×1 | A link and how far its upstream is. `link` of a wave without goals: the upstream wave's id, reason null. | `packages/agent-factory/src/wave-graph/goal-links.ts:237` |
| [`chainsAlong`](#interface-chainsAlong) | function | ×1 | ×1 | What `starts` wait for and what waits for them, each through the whole chain of `upstreamsOf` in its one direction: a… | `packages/agent-factory/src/wave-graph/goal-links.ts:130-136` |
| [`firstLoop`](#interface-firstLoop) | function | ×1 | ×1 | The loop through the first node of `nextOf` that is in one, as `loopThrough` names it; null without a loop. | `packages/agent-factory/src/wave-graph/goal-links.ts:164-170` |
| [`goalLinkLines`](#interface-goalLinkLines) | function | ×1 | ×3 | The lines to store for these links. | `packages/agent-factory/src/wave-graph/goal-links.ts:50-52` |
| [`goalsLinkingTo`](#interface-goalsLinkingTo) | function | ×1 | ×1 | The goals beside `goalIds` that link to one of them. | `packages/agent-factory/src/wave-graph/goal-links.ts:73-75` |
| [`goalsLosingUpstream`](#interface-goalsLosingUpstream) | function | ×1 | ×1 | The goals still live that linked to a goal deleted since `goalsBefore`. | `packages/agent-factory/src/wave-graph/goal-links.ts:78-81` |
| [`hasOtherLinksOrPlan`](#interface-hasOtherLinksOrPlan) | function | ×1 | ×1 | Whether a write changed the goal's stored links or its plan; `before` undefined: it added the goal. | `packages/agent-factory/src/wave-graph/goal-links.ts:84-86` |
| [`linkChains`](#interface-linkChains) | function | ×1 | ×2 | The goals `goalIds` wait for and those waiting for them, as `chainsAlong` reaches them. | `packages/agent-factory/src/wave-graph/goal-links.ts:122-124` |
| [`linkedOrder`](#interface-linkedOrder) | function | ×1 | ×1 | The specifications of the plan `planName` among all live `specifications`, in topological order of their links:… | `packages/agent-factory/src/wave-graph/goal-links.ts:89-103` |
| [`linksHolding`](#interface-linksHolding) | function | ×1 | ×1 | The links that still hold back `step`; empty: it may go on. | `packages/agent-factory/src/wave-graph/goal-links.ts:247-249` |
| [`linksOfGoals`](#interface-linksOfGoals) | function | ×1 | ×1 | The links of the goals `goalIds`, in stored order, one per upstream. | `packages/agent-factory/src/wave-graph/goal-links.ts:59-64` |
| [`pathBetween`](#interface-pathBetween) | function | ×1 | ×1 | The nodes from `start` to `end` along `nextOf`, both included; null when `end` is not reachable. | `packages/agent-factory/src/wave-graph/goal-links.ts:139-152` |
| [`linkOf`](#interface-linkOf) | function | ×0 | ×0 | The link of one stored line. | `packages/agent-factory/src/wave-graph/goal-links.ts:29-33` |

<a id="interface-goalLinksOf"></a>

**`goalLinksOf`** · `packages/agent-factory/src/wave-graph/goal-links.ts:45-47` · function · ×7 files · ×14 uses

```ts
export function goalLinksOf(specification: Item, specifications: readonly Item[]): GoalLink[]
```

The links of a stored specification, in stored order, older records included.

<a id="interface-GoalLink"></a>

**`GoalLink`** · `packages/agent-factory/src/wave-graph/goal-links.ts:13` · type · ×3 files · ×5 uses

```ts
export type GoalLink
```

One goal another needs; `reason` null when none was given.

<a id="interface-LinkChains"></a>

**`LinkChains`** · `packages/agent-factory/src/wave-graph/goal-links.ts:119` · type · ×2 files · ×2 uses

```ts
export type LinkChains
```

<a id="interface-UpstreamState"></a>

**`UpstreamState`** · `packages/agent-factory/src/wave-graph/goal-links.ts:16` · type · ×2 files · ×3 uses

```ts
export type UpstreamState
```

How far an upstream is, as the caller found it. `held`: the target of the dependent's plan holds its merge.

<a id="interface-linkFaults"></a>

**`linkFaults`** · `packages/agent-factory/src/wave-graph/goal-links.ts:224-234` · function · ×2 files · ×2 uses

```ts
export function linkFaults(specifications: readonly Item[], changedIds: ReadonlySet<string>): string[]
```

Every reason why the links of `changedIds` may not stand in this state of all live specification records; empty: they may.
Judges only what involves a changed goal, so that an old fault elsewhere refuses nothing.

<a id="interface-linksBeyondGoals"></a>

**`linksBeyondGoals`** · `packages/agent-factory/src/wave-graph/goal-links.ts:67-70` · function · ×2 files · ×3 uses

```ts
export function linksBeyondGoals(goalIds: readonly string[], specifications: readonly Item[]): GoalLink[]
```

The links of the goals a wave serves to goals beside them: a link among them holds nothing back.

<a id="interface-linksByGoal"></a>

**`linksByGoal`** · `packages/agent-factory/src/wave-graph/goal-links.ts:55-56` · constant · ×2 files · ×3 uses

```ts
export const linksByGoal
```

The links of every one of `specifications`, by its id.

<a id="interface-LinkStep"></a>

**`LinkStep`** · `packages/agent-factory/src/wave-graph/goal-links.ts:17` · type · ×1 files · ×1 uses

```ts
export type LinkStep
```

<a id="interface-UpstreamLink"></a>

**`UpstreamLink`** · `packages/agent-factory/src/wave-graph/goal-links.ts:237` · type · ×1 files · ×1 uses

```ts
export type UpstreamLink
```

A link and how far its upstream is. `link` of a wave without goals: the upstream wave's id, reason null.

<a id="interface-chainsAlong"></a>

**`chainsAlong`** · `packages/agent-factory/src/wave-graph/goal-links.ts:130-136` · function · ×1 files · ×1 uses

```ts
export function chainsAlong(upstreamsOf: ReadonlyMap<string, string[]>, starts: readonly string[]): LinkChains
```

What `starts` wait for and what waits for them, each through the whole chain of `upstreamsOf` in its one direction: a
dependent of an upstream is in neither.

<a id="interface-firstLoop"></a>

**`firstLoop`** · `packages/agent-factory/src/wave-graph/goal-links.ts:164-170` · function · ×1 files · ×1 uses

```ts
export function firstLoop(nextOf: ReadonlyMap<string, readonly string[]>): string[] | null
```

The loop through the first node of `nextOf` that is in one, as `loopThrough` names it; null without a loop.

<a id="interface-goalLinkLines"></a>

**`goalLinkLines`** · `packages/agent-factory/src/wave-graph/goal-links.ts:50-52` · function · ×1 files · ×3 uses

```ts
export function goalLinkLines(links: readonly GoalLink[]): string[]
```

The lines to store for these links.

<a id="interface-goalsLinkingTo"></a>

**`goalsLinkingTo`** · `packages/agent-factory/src/wave-graph/goal-links.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function goalsLinkingTo(goalIds: ReadonlySet<string>, specifications: readonly Item[]): Item[]
```

The goals beside `goalIds` that link to one of them.

<a id="interface-goalsLosingUpstream"></a>

**`goalsLosingUpstream`** · `packages/agent-factory/src/wave-graph/goal-links.ts:78-81` · function · ×1 files · ×1 uses

```ts
export function goalsLosingUpstream(goalsBefore: readonly Item[], goals: readonly Item[]): Item[]
```

The goals still live that linked to a goal deleted since `goalsBefore`.

<a id="interface-hasOtherLinksOrPlan"></a>

**`hasOtherLinksOrPlan`** · `packages/agent-factory/src/wave-graph/goal-links.ts:84-86` · function · ×1 files · ×1 uses

```ts
export function hasOtherLinksOrPlan(before: Item | undefined, after: Item): boolean
```

Whether a write changed the goal's stored links or its plan; `before` undefined: it added the goal.

<a id="interface-linkChains"></a>

**`linkChains`** · `packages/agent-factory/src/wave-graph/goal-links.ts:122-124` · function · ×1 files · ×2 uses

```ts
export function linkChains(specifications: readonly Item[], goalIds: readonly string[]): LinkChains
```

The goals `goalIds` wait for and those waiting for them, as `chainsAlong` reaches them.

<a id="interface-linkedOrder"></a>

**`linkedOrder`** · `packages/agent-factory/src/wave-graph/goal-links.ts:89-103` · function · ×1 files · ×1 uses

```ts
export function linkedOrder(planName: string, specifications: readonly Item[]): Item[]
```

The specifications of the plan `planName` among all live `specifications`, in topological order of their links: built-on first, ties in the given order.

<a id="interface-linksHolding"></a>

**`linksHolding`** · `packages/agent-factory/src/wave-graph/goal-links.ts:247-249` · function · ×1 files · ×1 uses

```ts
export function linksHolding(step: LinkStep, links: readonly UpstreamLink[]): GoalLink[]
```

The links that still hold back `step`; empty: it may go on.

<a id="interface-linksOfGoals"></a>

**`linksOfGoals`** · `packages/agent-factory/src/wave-graph/goal-links.ts:59-64` · function · ×1 files · ×1 uses

```ts
export function linksOfGoals(goalIds: ReadonlySet<string>, specifications: readonly Item[]): GoalLink[]
```

The links of the goals `goalIds`, in stored order, one per upstream.

<a id="interface-pathBetween"></a>

**`pathBetween`** · `packages/agent-factory/src/wave-graph/goal-links.ts:139-152` · function · ×1 files · ×1 uses

```ts
export function pathBetween(start: string, end: string, nextOf: ReadonlyMap<string, readonly string[]>): string[] | null
```

The nodes from `start` to `end` along `nextOf`, both included; null when `end` is not reachable.

<a id="interface-linkOf"></a>

**`linkOf`** · `packages/agent-factory/src/wave-graph/goal-links.ts:29-33` · function · ×0 files · ×0 uses

```ts
export function linkOf(line: string): GoalLink
```

The link of one stored line.
