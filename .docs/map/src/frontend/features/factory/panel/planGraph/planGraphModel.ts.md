# `src/frontend/features/factory/panel/planGraph/planGraphModel.ts`

The plan graph's model: what of the factory's `work` graph (`WorkGraph` of the brainstorm answer) is drawn, and what…

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](../decideInbox.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](PlanGraphDetails.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`](planGraphCrossings.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphLayout.ts`](planGraphLayout.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StateTone`](#interface-StateTone) | type | ×3 | ×10 | `owner`: the owner has to decide. `blocked`: does not go on by itself, first the affair of its wave's orchestrator. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:197` |
| [`GraphCard`](#interface-GraphCard) | interface | ×2 | ×2 | `isAwaitingPart`: opened, but drawn closed until its plan is loaded. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:24` |
| [`NodeFacts`](#interface-NodeFacts) | interface | ×2 | ×6 | What is known of a node beside `work`; times in ms since the epoch, null while unknown. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:243-267` |
| [`partingPaths`](#interface-partingPaths) | function | ×2 | ×2 | The paths to both ends of a connection from where they part: their first items are siblings, held by `parent`. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:94-103` |
| [`pathTo`](#interface-pathTo) | function | ×2 | ×2 | The item and all that hold it, the outermost first; empty for an unknown id. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:87-91` |
| [`shortTitle`](#interface-shortTitle) | function | ×2 | ×2 | The title without what its place in the graph or its state already says: `plan/wave: feat(scope): what` is `What`. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:392-396` |
| [`CardSummary`](#interface-CardSummary) | interface | ×1 | ×3 | What a card says of its node, in finished words: two equal summaries look the same. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:410-423` |
| [`GraphChain`](#interface-GraphChain) | interface | ×1 | ×2 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:141` |
| [`GraphRelation`](#interface-GraphRelation) | interface | ×1 | ×1 | `otherPlan`: the plan that holds `node`, null when it is the asked node's own or `node` is a plan itself. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:174` |
| [`NodeIssue`](#interface-NodeIssue) | interface | ×1 | ×2 | `decision`: waits for the owner. `blocked`: stuck, and itself the cause. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:240` |
| [`PlanCount`](#interface-PlanCount) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:532` |
| [`StateLook`](#interface-StateLook) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:198` |
| [`VisibleGraph`](#interface-VisibleGraph) | interface | ×1 | ×1 | `endedPlanCount`, `parkedPlanCount`: the plans a switch hides or reveals, the same number in both its positions. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:30` |
| [`WorkAgent`](#interface-WorkAgent) | interface | ×1 | ×1 | An agent of a node; times in ms since the epoch. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:234-238` |
| [`blockersOf`](#interface-blockersOf) | function | ×1 | ×1 | The blocked nodes that hold up a node stuck only behind others, over any number of nodes between; none for any other… | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:485-494` |
| [`builtLabel`](#interface-builtLabel) | function | ×1 | ×1 | How much of a running plan is built, e.g. `96%`: its specifications count only once whole waves are done. null for any… | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:521-524` |
| [`capitalized`](#interface-capitalized) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:398` |
| [`cardSummary`](#interface-cardSummary) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:427-445` |
| [`chainOf`](#interface-chainOf) | function | ×1 | ×1 | What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:150-171` |
| [`isParked`](#interface-isParked) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:74` |
| [`nodeFacts`](#interface-nodeFacts) | function | ×1 | ×1 | The facts of every node of `work`; the figures of a node missing in the graph are unknown. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:272-314` |
| [`nodeLook`](#interface-nodeLook) | function | ×1 | ×3 | A node's state in words and tone. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:460-469` |
| [`offeredActions`](#interface-offeredActions) | constant | ×1 | ×1 | What the owner may do to the node now. An earlier release still names `edit_links`, but a plan has no links of its own… | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:194` |
| [`planCounts`](#interface-planCounts) | function | ×1 | ×1 | The shown plans that have neither ended nor are parked, each counted once by what it needs, the owner's first; an empty… | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:549-558` |
| [`reachableFrom`](#interface-reachableFrom) | function | ×1 | ×1 | `startId` and every id reached from it over `nextIds`. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:572-577` |
| [`relationsOf`](#interface-relationsOf) | function | ×1 | ×1 | A node's direct links in both directions, over the whole `work`, also plans not shown. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:177-191` |
| [`roleLabels`](#interface-roleLabels) | constant | ×1 | ×1 | `2 coders`, `1 reviewer`. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:517-518` |
| [`visibleGraph`](#interface-visibleGraph) | function | ×1 | ×1 | The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`, ended… | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:45-69` |
| [`GraphConnection`](#interface-GraphConnection) | interface | ×0 | ×0 | Runs from the dependency (`source`) to the card waiting for it (`target`); `parent` is the innermost card that holds… | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:26-28` |
| [`GraphView`](#interface-GraphView) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:31-36` |
| [`SettledPlans`](#interface-SettledPlans) | type | ×0 | ×0 | The ended plans that are not loaded, by id. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:38` |
| [`figuresOf`](#interface-figuresOf) | function | ×0 | ×0 | Agents at work, time taken and cost, as far as known; `nowMs` null for an ended node, whose time is unknown without its… | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:380-389` |
| [`stateLook`](#interface-stateLook) | function | ×0 | ×0 | A state's words and tone; a newer factory's unknown state is shown as its own text. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:213-215` |
| [`waitLabel`](#interface-waitLabel) | function | ×0 | ×0 | What a waiting node waits for, in a few words, a parked plan first; null without an open link. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:401-407` |

<a id="interface-StateTone"></a>

**`StateTone`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:197` · type · ×3 files · ×10 uses

```ts
export type StateTone
```

`owner`: the owner has to decide. `blocked`: does not go on by itself, first the affair of its wave's orchestrator.

<a id="interface-GraphCard"></a>

**`GraphCard`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:24` · interface · ×2 files · ×2 uses

```ts
export interface GraphCard
```

`isAwaitingPart`: opened, but drawn closed until its plan is loaded.

<a id="interface-NodeFacts"></a>

**`NodeFacts`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:243-267` · interface · ×2 files · ×6 uses

```ts
export interface NodeFacts
```

What is known of a node beside `work`; times in ms since the epoch, null while unknown.

<a id="interface-partingPaths"></a>

**`partingPaths`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:94-103` · function · ×2 files · ×2 uses

```ts
export function partingPaths<Item extends Nested>(
  { source, target }: { source: string; target: string }, itemById: ReadonlyMap<string, Item>,
): { parent: string | null; sourcePath: Item[]; targetPath: Item[] }
```

The paths to both ends of a connection from where they part: their first items are siblings, held by `parent`.

<a id="interface-pathTo"></a>

**`pathTo`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:87-91` · function · ×2 files · ×2 uses

```ts
export function pathTo<Item extends Nested>(id: string | null, itemById: ReadonlyMap<string, Item>): Item[]
```

The item and all that hold it, the outermost first; empty for an unknown id.

<a id="interface-shortTitle"></a>

**`shortTitle`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:392-396` · function · ×2 files · ×2 uses

```ts
export function shortTitle({ kind, title }: Pick<WorkNode, "kind" | "title">): string
```

The title without what its place in the graph or its state already says: `plan/wave: feat(scope): what` is `What`.

<a id="interface-CardSummary"></a>

**`CardSummary`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:410-423` · interface · ×1 files · ×3 uses

```ts
export interface CardSummary
```

What a card says of its node, in finished words: two equal summaries look the same.

<a id="interface-GraphChain"></a>

**`GraphChain`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:141` · interface · ×1 files · ×2 uses

```ts
export interface GraphChain
```

<a id="interface-GraphRelation"></a>

**`GraphRelation`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:174` · interface · ×1 files · ×1 uses

```ts
export interface GraphRelation
```

`otherPlan`: the plan that holds `node`, null when it is the asked node's own or `node` is a plan itself.

<a id="interface-NodeIssue"></a>

**`NodeIssue`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:240` · interface · ×1 files · ×2 uses

```ts
export interface NodeIssue
```

`decision`: waits for the owner. `blocked`: stuck, and itself the cause.

<a id="interface-PlanCount"></a>

**`PlanCount`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:532` · interface · ×1 files · ×1 uses

```ts
export interface PlanCount
```

<a id="interface-StateLook"></a>

**`StateLook`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:198` · interface · ×1 files · ×1 uses

```ts
export interface StateLook
```

<a id="interface-VisibleGraph"></a>

**`VisibleGraph`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:30` · interface · ×1 files · ×1 uses

```ts
export interface VisibleGraph
```

`endedPlanCount`, `parkedPlanCount`: the plans a switch hides or reveals, the same number in both its positions.

<a id="interface-WorkAgent"></a>

**`WorkAgent`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:234-238` · interface · ×1 files · ×1 uses

```ts
export interface WorkAgent extends AgentEntry
```

An agent of a node; times in ms since the epoch.

<a id="interface-blockersOf"></a>

**`blockersOf`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:485-494` · function · ×1 files · ×1 uses

```ts
export function blockersOf(work: WorkGraph, node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): WorkNode[]
```

The blocked nodes that hold up a node stuck only behind others, over any number of nodes between; none for any other node.

<a id="interface-builtLabel"></a>

**`builtLabel`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:521-524` · function · ×1 files · ×1 uses

```ts
export function builtLabel({ kind, state }: WorkNode, facts: NodeFacts | undefined): string | null
```

How much of a running plan is built, e.g. `96%`: its specifications count only once whole waves are done. null for any other node.

<a id="interface-capitalized"></a>

**`capitalized`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:398` · constant · ×1 files · ×1 uses

```ts
export const capitalized
```

<a id="interface-cardSummary"></a>

**`cardSummary`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:427-445` · function · ×1 files · ×1 uses

```ts
export function cardSummary(
  node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>, nodeById: ReadonlyMap<string, WorkNode>, nowMs: number,
): CardSummary
```

<a id="interface-chainOf"></a>

**`chainOf`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:150-171` · function · ×1 files · ×1 uses

```ts
export function chainOf(graph: VisibleGraph, id: string): GraphChain
```

What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents.

- Its connections are only those on a path through the card
- A connection between a card's contents and a card outside counts as the card's too: an open plan waits through its waves
- Empty for an id without a visible card

<a id="interface-isParked"></a>

**`isParked`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:74` · constant · ×1 files · ×1 uses

```ts
export const isParked
```

<a id="interface-nodeFacts"></a>

**`nodeFacts`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:272-314` · function · ×1 files · ×1 uses

```ts
export function nodeFacts(
  work: WorkGraph, graphNodes: readonly BrainstormGraphNode[], decisionsByNodeId: ReadonlyMap<string, readonly DecisionItem[]> = NO_DECISIONS,
  settledPlans: SettledPlans = NO_SETTLED_PLANS,
): ReadonlyMap<string, NodeFacts>
```

The facts of every node of `work`; the figures of a node missing in the graph are unknown.

<a id="interface-nodeLook"></a>

**`nodeLook`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:460-469` · function · ×1 files · ×3 uses

```ts
export function nodeLook(node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): StateLook
```

A node's state in words and tone.

- Running work reads by its phase, where known, and as waiting while all it has left waits
- A node stuck only behind another blocked one waits
- A draft plan needs the owner only while a decision of his is open on it

<a id="interface-offeredActions"></a>

**`offeredActions`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:194` · constant · ×1 files · ×1 uses

```ts
export const offeredActions
```

What the owner may do to the node now. An earlier release still names `edit_links`, but a plan has no links of its own to edit.

<a id="interface-planCounts"></a>

**`planCounts`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:549-558` · function · ×1 files · ×1 uses

```ts
export function planCounts(work: WorkGraph, shownPlanIds: ReadonlySet<string>, factsById = NO_FACTS): PlanCount[]
```

The shown plans that have neither ended nor are parked, each counted once by what it needs, the owner's first; an empty group is left out.

<a id="interface-reachableFrom"></a>

**`reachableFrom`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:572-577` · function · ×1 files · ×1 uses

```ts
export function reachableFrom(startId: string, nextIds: (id: string) => string[]): Set<string>
```

`startId` and every id reached from it over `nextIds`.

<a id="interface-relationsOf"></a>

**`relationsOf`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:177-191` · function · ×1 files · ×1 uses

```ts
export function relationsOf(work: WorkGraph, id: string): { waitsFor: GraphRelation[]; neededBy: GraphRelation[] }
```

A node's direct links in both directions, over the whole `work`, also plans not shown.

<a id="interface-roleLabels"></a>

**`roleLabels`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:517-518` · constant · ×1 files · ×1 uses

```ts
export const roleLabels
```

`2 coders`, `1 reviewer`.

<a id="interface-visibleGraph"></a>

**`visibleGraph`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:45-69` · function · ×1 files · ×1 uses

```ts
export function visibleGraph(work: WorkGraph, view: GraphView): VisibleGraph
```

The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`, ended plans come last.

<a id="interface-GraphConnection"></a>

**`GraphConnection`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:26-28` · interface · ×0 files · ×0 uses

```ts
export interface GraphConnection
```

Runs from the dependency (`source`) to the card waiting for it (`target`); `parent` is the innermost card that holds both, null for none.

<a id="interface-GraphView"></a>

**`GraphView`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:31-36` · interface · ×0 files · ×0 uses

```ts
export interface GraphView
```

<a id="interface-SettledPlans"></a>

**`SettledPlans`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:38` · type · ×0 files · ×0 uses

```ts
export type SettledPlans
```

The ended plans that are not loaded, by id.

<a id="interface-figuresOf"></a>

**`figuresOf`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:380-389` · function · ×0 files · ×0 uses

```ts
export function figuresOf(facts: NodeFacts | undefined, nowMs: number | null): string[]
```

Agents at work, time taken and cost, as far as known; `nowMs` null for an ended node, whose time is unknown without its end.

<a id="interface-stateLook"></a>

**`stateLook`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:213-215` · function · ×0 files · ×0 uses

```ts
export function stateLook(state: string): StateLook
```

A state's words and tone; a newer factory's unknown state is shown as its own text.

<a id="interface-waitLabel"></a>

**`waitLabel`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:401-407` · function · ×0 files · ×0 uses

```ts
export function waitLabel(node: WorkNode, nodeById: ReadonlyMap<string, WorkNode>): string | null
```

What a waiting node waits for, in a few words, a parked plan first; null without an open link.
