# `src/frontend/features/pi/planGraph/planGraphModel.ts`

The rules of the plan graph: which plans, waves and tasks are shown, what connects them, and how states are worded.

Keeps the decisions about the factory's work graph (its plans, waves and tasks with their dependencies) apart from the drawing. The graph's surface, cards and details panel only show what is answered here.

Consumes:
- The factory's work graph; parents, dependencies, states and `waitingFor` are taken from it as given
- The brainstorm graph's agents, times and costs, and the owner's open decisions by node

Provides:
- The visible cards and connections, each parent before its children, and the numbers of ended and parked plans a switch hides or reveals
- The chain to highlight for a card: what it waits for and what waits for it, transitively, with their holders and contents
- A node's direct links both ways, also to plans not shown
- The plans a plan may still link to without closing a loop, and the link lines the factory accepts
- The one rule for a node's state in words and tone, used by card, plan counts and details
- The blocked nodes that hold up a node stuck only behind others, over any number of nodes between
- What a card says of its node in finished words: state or phase, the most pressing issue or what runs or is waited for, progress and figures
- The facts of each node: its agents, the roles at work and the issues on it or below it, its running parts, time, cost and progress
- The number of shown plans per group: need the owner, blocked, running, in review, merging, waiting; each plan once, parked plans never

Invariants:
- A brainstorm can hold thousands of nodes: each function indexes once and stays linear in nodes and links
- The parent-before-child order of the cards is relied on by the layout and by the chain's single pass
- An issue is one per cause: a node stuck behind a stuck sibling is left out unless it also waits for a cancelled one, else one failure counts once per node behind it
- Only the open decisions handed in tell that the owner is needed; no rule here derives it from a draft plan's state or specifications, else graph and Decide inbox disagree
- An ended node has no issues and hides those below it from its holders

Facts:
- A running node with no agent of its own at work whose unfinished parts all wait reads as the wait of one of them, one with a `waitingFor` first
- Pending tasks of a wave waiting for a gate proof have no `waitingFor` and claim no reason of their own
- An unknown `waitingFor` keeps the plain waiting words and puts the factory's `why` on the card
- A wait card names a parked dependency first, as parked
- A parked plan is drawn only while parked plans are shown; while hidden it keeps no ended plan it links to in the drawing
- A draft plan without an open decision reads as being planned and counts as waiting: the factory refuses to start a plan without specifications
- With facts a node stuck only behind another reads as waiting wherever it is named; without them the state alone decides
- A running node reads as its phase, or as that of its only running part; review and merging have tones of their own
- Finished and cancelled plans are hidden by default, except those a drawn plan still to start links to directly
- The counts of ended and of parked plans are each the same whether their own switch is on or off; the ended count can change with the parked switch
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

- [`src/frontend/features/pi/brainstormOverview.ts`](../brainstormOverview.ts.md)
- [`src/frontend/features/pi/decideInbox.ts`](../decideInbox.ts.md)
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
| [`StateTone`](#interface-StateTone) | type | ×3 | ×10 | `owner`: the owner has to decide. `blocked`: does not go on by itself, first the affair of its wave's orchestrator. | `src/frontend/features/pi/planGraph/planGraphModel.ts:124` |
| [`NodeFacts`](#interface-NodeFacts) | interface | ×2 | ×6 | What is known of a node beside `work`; times in ms since the epoch, null while unknown. | `src/frontend/features/pi/planGraph/planGraphModel.ts:170-194` |
| [`shortTitle`](#interface-shortTitle) | function | ×2 | ×2 | The title without what its place in the graph or its state already says: `plan/wave: feat(scope): what` is `What`. | `src/frontend/features/pi/planGraph/planGraphModel.ts:321-325` |
| [`CardSummary`](#interface-CardSummary) | interface | ×1 | ×3 | What a card says of its node, in finished words: two equal summaries look the same. | `src/frontend/features/pi/planGraph/planGraphModel.ts:339-352` |
| [`GraphCard`](#interface-GraphCard) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:18` |
| [`GraphChain`](#interface-GraphChain) | interface | ×1 | ×2 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:81` |
| [`GraphRelation`](#interface-GraphRelation) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:108` |
| [`NodeIssue`](#interface-NodeIssue) | interface | ×1 | ×2 | `decision`: waits for the owner. `blocked`: stuck, and itself the cause. | `src/frontend/features/pi/planGraph/planGraphModel.ts:167` |
| [`PlanCount`](#interface-PlanCount) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:461` |
| [`StateLook`](#interface-StateLook) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:125` |
| [`VisibleGraph`](#interface-VisibleGraph) | interface | ×1 | ×1 | `endedPlanCount`, `parkedPlanCount`: the plans a switch hides or reveals, the same number in both its positions. | `src/frontend/features/pi/planGraph/planGraphModel.ts:24` |
| [`WorkAgent`](#interface-WorkAgent) | interface | ×1 | ×1 | An agent of a node; times in ms since the epoch. | `src/frontend/features/pi/planGraph/planGraphModel.ts:161-165` |
| [`blockersOf`](#interface-blockersOf) | function | ×1 | ×1 | The blocked nodes that hold up a node stuck only behind others, over any number of nodes between; none for any other… | `src/frontend/features/pi/planGraph/planGraphModel.ts:414-423` |
| [`builtLabel`](#interface-builtLabel) | function | ×1 | ×1 | How much of a running plan is built, e.g. `96%`: its specifications count only once whole waves are done. null for any… | `src/frontend/features/pi/planGraph/planGraphModel.ts:450-453` |
| [`capitalized`](#interface-capitalized) | constant | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:327` |
| [`cardSummary`](#interface-cardSummary) | function | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:356-374` |
| [`chainOf`](#interface-chainOf) | function | ×1 | ×1 | What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents. | `src/frontend/features/pi/planGraph/planGraphModel.ts:88-106` |
| [`isParked`](#interface-isParked) | constant | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:59` |
| [`linkCandidates`](#interface-linkCandidates) | function | ×1 | ×1 | The plans `planId` may still link to without closing a loop. | `src/frontend/features/pi/planGraph/planGraphModel.ts:490-497` |
| [`linkLines`](#interface-linkLines) | function | ×1 | ×1 | A plan's `after` lines (contract plan-links): `&lt;id>` or `&lt;id>: &lt;reason>`. | `src/frontend/features/pi/planGraph/planGraphModel.ts:500-505` |
| [`minutesLabel`](#interface-minutesLabel) | function | ×1 | ×1 | `45m`, `1h05m`: whole minutes, for figures that are not refreshed every second. | `src/frontend/features/pi/planGraph/planGraphModel.ts:301-306` |
| [`nodeFacts`](#interface-nodeFacts) | function | ×1 | ×1 | The facts of every node of `work`; the figures of a node missing in the graph are unknown. | `src/frontend/features/pi/planGraph/planGraphModel.ts:199-238` |
| [`nodeLook`](#interface-nodeLook) | function | ×1 | ×3 | A node's state in words and tone. | `src/frontend/features/pi/planGraph/planGraphModel.ts:389-398` |
| [`planCounts`](#interface-planCounts) | function | ×1 | ×1 | The shown plans that have neither ended nor are parked, each counted once by what it needs, the owner's first; an empty… | `src/frontend/features/pi/planGraph/planGraphModel.ts:478-487` |
| [`relationsOf`](#interface-relationsOf) | function | ×1 | ×1 | A node's direct links in both directions, over the whole `work`, also plans not shown. | `src/frontend/features/pi/planGraph/planGraphModel.ts:111-119` |
| [`roleLabels`](#interface-roleLabels) | constant | ×1 | ×1 | `2 coders`, `1 reviewer`. | `src/frontend/features/pi/planGraph/planGraphModel.ts:446-447` |
| [`visibleGraph`](#interface-visibleGraph) | function | ×1 | ×1 | The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`, ended… | `src/frontend/features/pi/planGraph/planGraphModel.ts:35-57` |
| [`GraphConnection`](#interface-GraphConnection) | interface | ×0 | ×0 | Runs from the dependency (`source`) to the node waiting for it (`target`); `parent` holds both. | `src/frontend/features/pi/planGraph/planGraphModel.ts:20-22` |
| [`GraphView`](#interface-GraphView) | interface | ×0 | ×0 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:25-29` |
| [`figuresOf`](#interface-figuresOf) | function | ×0 | ×0 | Agents at work, time taken and cost, as far as known; `nowMs` null for an ended node, whose time is unknown without its… | `src/frontend/features/pi/planGraph/planGraphModel.ts:309-318` |
| [`stateLook`](#interface-stateLook) | function | ×0 | ×0 | A state's words and tone; a newer factory's unknown state is shown as its own text. | `src/frontend/features/pi/planGraph/planGraphModel.ts:140-142` |
| [`waitLabel`](#interface-waitLabel) | function | ×0 | ×0 | What a waiting node waits for, in a few words, a parked plan first; null without an open link. | `src/frontend/features/pi/planGraph/planGraphModel.ts:330-336` |

<a id="interface-StateTone"></a>

**`StateTone`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:124` · type · ×3 files · ×10 uses

```ts
export type StateTone
```

`owner`: the owner has to decide. `blocked`: does not go on by itself, first the affair of its wave's orchestrator.

<a id="interface-NodeFacts"></a>

**`NodeFacts`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:170-194` · interface · ×2 files · ×6 uses

```ts
export interface NodeFacts
```

What is known of a node beside `work`; times in ms since the epoch, null while unknown.

<a id="interface-shortTitle"></a>

**`shortTitle`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:321-325` · function · ×2 files · ×2 uses

```ts
export function shortTitle({ kind, title }: Pick<WorkNode, "kind" | "title">): string
```

The title without what its place in the graph or its state already says: `plan/wave: feat(scope): what` is `What`.

<a id="interface-CardSummary"></a>

**`CardSummary`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:339-352` · interface · ×1 files · ×3 uses

```ts
export interface CardSummary
```

What a card says of its node, in finished words: two equal summaries look the same.

<a id="interface-GraphCard"></a>

**`GraphCard`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:18` · interface · ×1 files · ×1 uses

```ts
export interface GraphCard
```

<a id="interface-GraphChain"></a>

**`GraphChain`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:81` · interface · ×1 files · ×2 uses

```ts
export interface GraphChain
```

<a id="interface-GraphRelation"></a>

**`GraphRelation`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:108` · interface · ×1 files · ×1 uses

```ts
export interface GraphRelation
```

<a id="interface-NodeIssue"></a>

**`NodeIssue`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:167` · interface · ×1 files · ×2 uses

```ts
export interface NodeIssue
```

`decision`: waits for the owner. `blocked`: stuck, and itself the cause.

<a id="interface-PlanCount"></a>

**`PlanCount`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:461` · interface · ×1 files · ×1 uses

```ts
export interface PlanCount
```

<a id="interface-StateLook"></a>

**`StateLook`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:125` · interface · ×1 files · ×1 uses

```ts
export interface StateLook
```

<a id="interface-VisibleGraph"></a>

**`VisibleGraph`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:24` · interface · ×1 files · ×1 uses

```ts
export interface VisibleGraph
```

`endedPlanCount`, `parkedPlanCount`: the plans a switch hides or reveals, the same number in both its positions.

<a id="interface-WorkAgent"></a>

**`WorkAgent`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:161-165` · interface · ×1 files · ×1 uses

```ts
export interface WorkAgent extends AgentEntry
```

An agent of a node; times in ms since the epoch.

<a id="interface-blockersOf"></a>

**`blockersOf`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:414-423` · function · ×1 files · ×1 uses

```ts
export function blockersOf(work: WorkGraph, node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): WorkNode[]
```

The blocked nodes that hold up a node stuck only behind others, over any number of nodes between; none for any other node.

<a id="interface-builtLabel"></a>

**`builtLabel`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:450-453` · function · ×1 files · ×1 uses

```ts
export function builtLabel({ kind, state }: WorkNode, facts: NodeFacts | undefined): string | null
```

How much of a running plan is built, e.g. `96%`: its specifications count only once whole waves are done. null for any other node.

<a id="interface-capitalized"></a>

**`capitalized`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:327` · constant · ×1 files · ×1 uses

```ts
export const capitalized
```

<a id="interface-cardSummary"></a>

**`cardSummary`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:356-374` · function · ×1 files · ×1 uses

```ts
export function cardSummary(
  node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>, nodeById: ReadonlyMap<string, WorkNode>, nowMs: number,
): CardSummary
```

<a id="interface-chainOf"></a>

**`chainOf`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:88-106` · function · ×1 files · ×1 uses

```ts
export function chainOf(graph: VisibleGraph, id: string): GraphChain
```

What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents.

Its connections are only those on a path through the card. Empty for an id without a visible card.

<a id="interface-isParked"></a>

**`isParked`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:59` · constant · ×1 files · ×1 uses

```ts
export const isParked
```

<a id="interface-linkCandidates"></a>

**`linkCandidates`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:490-497` · function · ×1 files · ×1 uses

```ts
export function linkCandidates(work: WorkGraph, planId: string): WorkNode[]
```

The plans `planId` may still link to without closing a loop.

<a id="interface-linkLines"></a>

**`linkLines`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:500-505` · function · ×1 files · ×1 uses

```ts
export function linkLines(links: readonly Pick<WorkLink, "id" | "reason">[]): string[]
```

A plan's `after` lines (contract plan-links): `<id>` or `<id>: <reason>`.

<a id="interface-minutesLabel"></a>

**`minutesLabel`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:301-306` · function · ×1 files · ×1 uses

```ts
export function minutesLabel(ms: number): string
```

`45m`, `1h05m`: whole minutes, for figures that are not refreshed every second.

<a id="interface-nodeFacts"></a>

**`nodeFacts`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:199-238` · function · ×1 files · ×1 uses

```ts
export function nodeFacts(
  work: WorkGraph, graphNodes: readonly BrainstormGraphNode[], decisionsByNodeId: ReadonlyMap<string, readonly DecisionItem[]> = NO_DECISIONS,
): ReadonlyMap<string, NodeFacts>
```

The facts of every node of `work`; the figures of a node missing in the graph are unknown.

<a id="interface-nodeLook"></a>

**`nodeLook`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:389-398` · function · ×1 files · ×3 uses

```ts
export function nodeLook(node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): StateLook
```

A node's state in words and tone.

- Running work reads by its phase, where known, and as waiting while all it has left waits
- A node stuck only behind a blocked sibling waits
- A draft plan needs the owner only while a decision of his is open on it

<a id="interface-planCounts"></a>

**`planCounts`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:478-487` · function · ×1 files · ×1 uses

```ts
export function planCounts(work: WorkGraph, shownPlanIds: ReadonlySet<string>, factsById = NO_FACTS): PlanCount[]
```

The shown plans that have neither ended nor are parked, each counted once by what it needs, the owner's first; an empty group is left out.

<a id="interface-relationsOf"></a>

**`relationsOf`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:111-119` · function · ×1 files · ×1 uses

```ts
export function relationsOf(work: WorkGraph, id: string): { waitsFor: GraphRelation[]; neededBy: GraphRelation[] }
```

A node's direct links in both directions, over the whole `work`, also plans not shown.

<a id="interface-roleLabels"></a>

**`roleLabels`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:446-447` · constant · ×1 files · ×1 uses

```ts
export const roleLabels
```

`2 coders`, `1 reviewer`.

<a id="interface-visibleGraph"></a>

**`visibleGraph`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:35-57` · function · ×1 files · ×1 uses

```ts
export function visibleGraph(work: WorkGraph, view: GraphView): VisibleGraph
```

The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`, ended plans come last.

<a id="interface-GraphConnection"></a>

**`GraphConnection`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:20-22` · interface · ×0 files · ×0 uses

```ts
export interface GraphConnection
```

Runs from the dependency (`source`) to the node waiting for it (`target`); `parent` holds both.

<a id="interface-GraphView"></a>

**`GraphView`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:25-29` · interface · ×0 files · ×0 uses

```ts
export interface GraphView
```

<a id="interface-figuresOf"></a>

**`figuresOf`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:309-318` · function · ×0 files · ×0 uses

```ts
export function figuresOf(facts: NodeFacts | undefined, nowMs: number | null): string[]
```

Agents at work, time taken and cost, as far as known; `nowMs` null for an ended node, whose time is unknown without its end.

<a id="interface-stateLook"></a>

**`stateLook`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:140-142` · function · ×0 files · ×0 uses

```ts
export function stateLook(state: string): StateLook
```

A state's words and tone; a newer factory's unknown state is shown as its own text.

<a id="interface-waitLabel"></a>

**`waitLabel`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:330-336` · function · ×0 files · ×0 uses

```ts
export function waitLabel(node: WorkNode, nodeById: ReadonlyMap<string, WorkNode>): string | null
```

What a waiting node waits for, in a few words, a parked plan first; null without an open link.
