# `src/frontend/features/pi/planGraph/planGraphModel.ts`

The rules of the plan graph: which plans, waves and tasks are shown, what connects them, and how states are worded.

Keeps the decisions about the factory's work graph (its plans, waves and tasks with their dependencies) apart from the drawing. The graph's surface, cards and details panel only show what is answered here.

Consumes:
- The factory's work graph; parents, dependencies and states are taken from it as given
- The brainstorm graph's agents, times and costs, and the owner's open decisions by node

Provides:
- The visible cards and connections, each parent before its children
- The chain to highlight for a card: what it waits for and what waits for it, transitively, with their holders and contents
- A node's direct links both ways, also to plans not shown
- The plans a plan may still link to without closing a loop, and the link lines the factory accepts
- The one rule for a node's state in words and tone, used by card, plan counts and details
- The blocked nodes that hold up a node stuck only behind others, over any number of nodes between
- What a card says of its node in finished words: state or phase, the most pressing issue or what runs or is waited for, progress and figures
- The facts of each node: its agents, the roles at work and the issues on it or below it, its running parts, time, cost and progress
- The number of shown plans per group: need the owner, blocked, running, waiting; each plan once

Invariants:
- A brainstorm can hold thousands of nodes: each function indexes once and stays linear in nodes and links
- The parent-before-child order of the cards is relied on by the layout and by the chain's single pass
- An issue is one per cause: a node stuck behind a stuck sibling is left out unless it also waits for a cancelled one, else one failure counts once per node behind it
- Only the open decisions handed in tell that the owner is needed; no rule here derives it from a draft plan's state or specifications, else graph and Decide inbox disagree
- An ended node has no issues and hides those below it from its holders

Facts:
- A draft plan without an open decision reads as being planned and counts as waiting: the factory refuses to start a plan without specifications
- With facts a node stuck only behind another reads as waiting wherever it is named; without them the state alone decides, as it does for the bare words of a state
- A running node reads as its phase, or as that of its only running part
- Finished and cancelled plans are hidden by default, except those a shown plan still to start links to directly
- The count of ended plans is the same whether they are shown or hidden
- A connection is drawn only when both of its cards are visible, and counts as moving while its source runs
- Links to nodes missing from the work graph are left out of a node's relations
- A state unknown to this version is shown as its own text in a quiet tone
- A link's reason is collapsed to one line, since each link is one line `<id>: <reason>`
- The graph lists a plan's architect at the plan's waves; it is counted and listed at the plan
- An agent without its role in the graph is in the agent count but not among the agents or roles
- A running plan's progress is a percentage of its tasks, since its specifications count only once whole waves are done
- An ended node without a known end shows no run time

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)
- [`src/frontend/features/pi/planGraph/StateDot.tsx`](StateDot.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NodeFacts`](#interface-NodeFacts) | interface | ×2 | ×2 | A node's figures from the brainstorm's graph; times in ms since the epoch, null while unknown. | `src/frontend/features/pi/planGraph/planGraphModel.ts:137-149` |
| [`StateTone`](#interface-StateTone) | type | ×2 | ×4 | `owner`: does not go on without the owner. | `src/frontend/features/pi/planGraph/planGraphModel.ts:112` |
| [`figuresOf`](#interface-figuresOf) | function | ×2 | ×2 | Agents at work, time taken and cost, as far as known. | `src/frontend/features/pi/planGraph/planGraphModel.ts:204-212` |
| [`stateLook`](#interface-stateLook) | function | ×2 | ×2 | A state's words and tone; a newer factory's unknown state is shown as its own text. | `src/frontend/features/pi/planGraph/planGraphModel.ts:127-129` |
| [`GraphCard`](#interface-GraphCard) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:10` |
| [`GraphChain`](#interface-GraphChain) | interface | ×1 | ×2 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:69` |
| [`GraphRelation`](#interface-GraphRelation) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:96` |
| [`PlanCount`](#interface-PlanCount) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:228` |
| [`VisibleGraph`](#interface-VisibleGraph) | interface | ×1 | ×2 | `endedPlanCount`: the plans the ended switch hides or reveals, the same number in both positions. | `src/frontend/features/pi/planGraph/planGraphModel.ts:16` |
| [`chainOf`](#interface-chainOf) | function | ×1 | ×1 | What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents. | `src/frontend/features/pi/planGraph/planGraphModel.ts:76-94` |
| [`linkCandidates`](#interface-linkCandidates) | function | ×1 | ×1 | The plans `planId` may still link to without closing a loop. | `src/frontend/features/pi/planGraph/planGraphModel.ts:246-253` |
| [`linkLines`](#interface-linkLines) | function | ×1 | ×1 | A plan's `after` lines (contract plan-links): `&lt;id>` or `&lt;id>: &lt;reason>`. | `src/frontend/features/pi/planGraph/planGraphModel.ts:256-261` |
| [`nodeFacts`](#interface-nodeFacts) | function | ×1 | ×1 | The facts of every node of `work`; a node missing in the graph has none. | `src/frontend/features/pi/planGraph/planGraphModel.ts:152-183` |
| [`planCounts`](#interface-planCounts) | function | ×1 | ×1 | The shown plans that have not ended, counted by what they need, the owner's first; an empty group is left out. | `src/frontend/features/pi/planGraph/planGraphModel.ts:235-243` |
| [`relationsOf`](#interface-relationsOf) | function | ×1 | ×1 | A node's direct links in both directions, over the whole `work`, also plans not shown. | `src/frontend/features/pi/planGraph/planGraphModel.ts:99-107` |
| [`shortTitle`](#interface-shortTitle) | function | ×1 | ×1 | The title without what its place in the graph or its state already says: `plan/wave: feat(scope): what` is `What`. | `src/frontend/features/pi/planGraph/planGraphModel.ts:215-219` |
| [`visibleGraph`](#interface-visibleGraph) | function | ×1 | ×1 | The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`, ended… | `src/frontend/features/pi/planGraph/planGraphModel.ts:27-47` |
| [`waitLabel`](#interface-waitLabel) | function | ×1 | ×1 | What a waiting node waits for, in a few words; null without an open link. | `src/frontend/features/pi/planGraph/planGraphModel.ts:222-226` |
| [`GraphConnection`](#interface-GraphConnection) | interface | ×0 | ×0 | Runs from the dependency (`source`) to the node waiting for it (`target`); `parent` holds both. | `src/frontend/features/pi/planGraph/planGraphModel.ts:12-14` |
| [`GraphView`](#interface-GraphView) | interface | ×0 | ×0 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:17-21` |
| [`StateLook`](#interface-StateLook) | interface | ×0 | ×0 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:113` |
| [`minutesLabel`](#interface-minutesLabel) | function | ×0 | ×0 | `45m`, `1h05m`: whole minutes, for figures that are not refreshed every second. | `src/frontend/features/pi/planGraph/planGraphModel.ts:196-201` |

<a id="interface-NodeFacts"></a>

**`NodeFacts`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:137-149` · interface · ×2 files · ×2 uses

```ts
export interface NodeFacts
```

A node's figures from the brainstorm's graph; times in ms since the epoch, null while unknown.

<a id="interface-StateTone"></a>

**`StateTone`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:112` · type · ×2 files · ×4 uses

```ts
export type StateTone
```

`owner`: does not go on without the owner.

<a id="interface-figuresOf"></a>

**`figuresOf`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:204-212` · function · ×2 files · ×2 uses

```ts
export function figuresOf(facts: NodeFacts | undefined, nowMs: number): string[]
```

Agents at work, time taken and cost, as far as known.

<a id="interface-stateLook"></a>

**`stateLook`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:127-129` · function · ×2 files · ×2 uses

```ts
export function stateLook(state: string): StateLook
```

A state's words and tone; a newer factory's unknown state is shown as its own text.

<a id="interface-GraphCard"></a>

**`GraphCard`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:10` · interface · ×1 files · ×1 uses

```ts
export interface GraphCard
```

<a id="interface-GraphChain"></a>

**`GraphChain`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:69` · interface · ×1 files · ×2 uses

```ts
export interface GraphChain
```

<a id="interface-GraphRelation"></a>

**`GraphRelation`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:96` · interface · ×1 files · ×1 uses

```ts
export interface GraphRelation
```

<a id="interface-PlanCount"></a>

**`PlanCount`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:228` · interface · ×1 files · ×1 uses

```ts
export interface PlanCount
```

<a id="interface-VisibleGraph"></a>

**`VisibleGraph`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:16` · interface · ×1 files · ×2 uses

```ts
export interface VisibleGraph
```

`endedPlanCount`: the plans the ended switch hides or reveals, the same number in both positions.

<a id="interface-chainOf"></a>

**`chainOf`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:76-94` · function · ×1 files · ×1 uses

```ts
export function chainOf(graph: VisibleGraph, id: string): GraphChain
```

What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents.

Its connections are only those on a path through the card. Empty for an id without a visible card.

<a id="interface-linkCandidates"></a>

**`linkCandidates`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:246-253` · function · ×1 files · ×1 uses

```ts
export function linkCandidates(work: WorkGraph, planId: string): WorkNode[]
```

The plans `planId` may still link to without closing a loop.

<a id="interface-linkLines"></a>

**`linkLines`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:256-261` · function · ×1 files · ×1 uses

```ts
export function linkLines(links: readonly Pick<WorkLink, "id" | "reason">[]): string[]
```

A plan's `after` lines (contract plan-links): `<id>` or `<id>: <reason>`.

<a id="interface-nodeFacts"></a>

**`nodeFacts`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:152-183` · function · ×1 files · ×1 uses

```ts
export function nodeFacts(work: WorkGraph, graphNodes: readonly BrainstormGraphNode[]): ReadonlyMap<string, NodeFacts>
```

The facts of every node of `work`; a node missing in the graph has none.

<a id="interface-planCounts"></a>

**`planCounts`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:235-243` · function · ×1 files · ×1 uses

```ts
export function planCounts(work: WorkGraph, shownPlanIds: ReadonlySet<string>): PlanCount[]
```

The shown plans that have not ended, counted by what they need, the owner's first; an empty group is left out.

<a id="interface-relationsOf"></a>

**`relationsOf`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:99-107` · function · ×1 files · ×1 uses

```ts
export function relationsOf(work: WorkGraph, id: string): { waitsFor: GraphRelation[]; neededBy: GraphRelation[] }
```

A node's direct links in both directions, over the whole `work`, also plans not shown.

<a id="interface-shortTitle"></a>

**`shortTitle`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:215-219` · function · ×1 files · ×1 uses

```ts
export function shortTitle({ kind, title }: Pick<WorkNode, "kind" | "title">): string
```

The title without what its place in the graph or its state already says: `plan/wave: feat(scope): what` is `What`.

<a id="interface-visibleGraph"></a>

**`visibleGraph`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:27-47` · function · ×1 files · ×1 uses

```ts
export function visibleGraph(work: WorkGraph, view: GraphView): VisibleGraph
```

The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`, ended plans come last.

<a id="interface-waitLabel"></a>

**`waitLabel`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:222-226` · function · ×1 files · ×1 uses

```ts
export function waitLabel(node: WorkNode, nodeById: ReadonlyMap<string, WorkNode>): string | null
```

What a waiting node waits for, in a few words; null without an open link.

<a id="interface-GraphConnection"></a>

**`GraphConnection`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:12-14` · interface · ×0 files · ×0 uses

```ts
export interface GraphConnection
```

Runs from the dependency (`source`) to the node waiting for it (`target`); `parent` holds both.

<a id="interface-GraphView"></a>

**`GraphView`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:17-21` · interface · ×0 files · ×0 uses

```ts
export interface GraphView
```

<a id="interface-StateLook"></a>

**`StateLook`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:113` · interface · ×0 files · ×0 uses

```ts
export interface StateLook
```

<a id="interface-minutesLabel"></a>

**`minutesLabel`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:196-201` · function · ×0 files · ×0 uses

```ts
export function minutesLabel(ms: number): string
```

`45m`, `1h05m`: whole minutes, for figures that are not refreshed every second.
