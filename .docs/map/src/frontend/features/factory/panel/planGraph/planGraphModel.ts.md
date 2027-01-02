# `src/frontend/features/factory/panel/planGraph/planGraphModel.ts`

Turns the factory's work graph into the plan graph's cards, connections, facts and words

Consumes:
- The `work` graph of the brainstorm answer
- The brainstorm graph's nodes, open decisions and settled plans, for what `work` does not tell

Provides:
- The visible cards and connections, the chain of a selected card, and each node's facts, words and tone
- The counts of plans by state for the toolbar

Invariants:
- Parents, dependencies and states are read from `work` as given, never derived from other parts of the brainstorm
- A node's words and tone come from `nodeLook`, never from `state` alone, in cards, counts and details
- There is one issue per cause, not one per node waiting behind it, and every unended holder of the cause carries it
- A parked plan is drawn only on request and is left out of the state counts; while hidden, its links keep no ended plan in the drawing

Facts:
- A brainstorm holds thousands of nodes, so every function has to stay linear in nodes and links

## Directory

- [`src/frontend/features/factory/panel/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](../decideInbox.ts.md)
- [`src/frontend/features/factory/panel/planStatus.ts`](../planStatus.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](../FactoryTree.tsx.md)
- [`src/frontend/features/factory/panel/NodeDetails.tsx`](../NodeDetails.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../PlanTree.tsx.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](../brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](../fastLaneCards.ts.md)
- [`src/frontend/features/factory/panel/planChangelog.ts`](../planChangelog.ts.md)
- [`src/frontend/features/factory/panel/planGoals.ts`](../planGoals.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](PlanGraph.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/StateDot.tsx`](StateDot.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`](planGraphCrossings.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphLayout.ts`](planGraphLayout.ts.md)
- [`src/frontend/features/factory/panel/planStatus.ts`](../planStatus.ts.md)
- [`src/frontend/features/factory/panel/taskLook.ts`](../taskLook.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](../usePlanPages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`shortTitle`](#interface-shortTitle) | function | ×8 | ×11 | `plan/wave: feat(scope): what` is `What`. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:363-367` |
| [`StateLook`](#interface-StateLook) | interface | ×7 | ×19 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:182` |
| [`StateTone`](#interface-StateTone) | type | ×6 | ×12 | `owner`: the owner has to decide. `blocked`: does not go on by itself. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:181` |
| [`NodeFacts`](#interface-NodeFacts) | interface | ×5 | ×10 | What is known of a node beside `work`; times in ms since the epoch, null while unknown. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:219-245` |
| [`nodeLook`](#interface-nodeLook) | function | ×4 | ×8 | A node's state in words and tone, which the raw `state` does not give. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:423-431` |
| [`progressLabel`](#interface-progressLabel) | constant | ×4 | ×6 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:482` |
| [`cardSummary`](#interface-cardSummary) | function | ×3 | ×3 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:393-409` |
| [`GraphCard`](#interface-GraphCard) | interface | ×2 | ×2 | `isAwaitingPart`: opened, but drawn closed until its plan is loaded. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:12` |
| [`WorkAgent`](#interface-WorkAgent) | interface | ×2 | ×3 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:210-214` |
| [`partingPaths`](#interface-partingPaths) | function | ×2 | ×2 | The paths to both ends of a connection from where they part: their first items are siblings, held by `parent`. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:84-93` |
| [`pathTo`](#interface-pathTo) | function | ×2 | ×3 | The item and all that hold it, the outermost first. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:77-81` |
| [`runningTime`](#interface-runningTime) | function | ×2 | ×2 | How long the work runs or ran, null while unknown. In finished words, as `CardSummary`. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:475-480` |
| [`CardSummary`](#interface-CardSummary) | interface | ×1 | ×5 | In finished words: two equal summaries look the same. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:381-389` |
| [`GraphChain`](#interface-GraphChain) | interface | ×1 | ×2 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:131` |
| [`GraphRelation`](#interface-GraphRelation) | interface | ×1 | ×1 | `otherPlan` is null when `node` lies in the asked node's own plan or is a plan itself. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:161` |
| [`NodeIssue`](#interface-NodeIssue) | interface | ×1 | ×2 | `decision`: waits for the owner. `blocked`: stuck, and itself the cause. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:216` |
| [`PlanCount`](#interface-PlanCount) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:484` |
| [`Progress`](#interface-Progress) | interface | ×1 | ×2 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:246` |
| [`VisibleGraph`](#interface-VisibleGraph) | interface | ×1 | ×1 | The counts are of the plans a switch hides or reveals, the same in both its positions. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:18` |
| [`blockersOf`](#interface-blockersOf) | function | ×1 | ×1 | The blocked nodes that hold up a node stuck only behind others, over any number of nodes between; none for any other… | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:440-449` |
| [`capitalized`](#interface-capitalized) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:369` |
| [`chainOf`](#interface-chainOf) | function | ×1 | ×1 | What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and… | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:137-158` |
| [`nodeFacts`](#interface-nodeFacts) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:250-294` |
| [`planCounts`](#interface-planCounts) | function | ×1 | ×1 | Counts each shown plan that is neither ended nor parked once, by what it needs most. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:500-509` |
| [`reachableFrom`](#interface-reachableFrom) | function | ×1 | ×1 | `startId` and every id reached from it over `nextIds`. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:512-517` |
| [`relationsOf`](#interface-relationsOf) | function | ×1 | ×1 | A node's direct links in both directions, also to plans not shown. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:164-178` |
| [`roleLabels`](#interface-roleLabels) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:471-472` |
| [`stateLook`](#interface-stateLook) | function | ×1 | ×1 | A state's words and tone; a newer factory's unknown state is shown as its own text. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:197-199` |
| [`visibleGraph`](#interface-visibleGraph) | function | ×1 | ×1 | A parent comes before its children, siblings keep the order of `work.nodes`, ended plans come last. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:35-59` |
| [`GraphConnection`](#interface-GraphConnection) | interface | ×0 | ×0 | `source` is the dependency of `target`; `parent` is the innermost card that holds both. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:14-16` |
| [`GraphView`](#interface-GraphView) | interface | ×0 | ×0 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:19-26` |
| [`SettledPlans`](#interface-SettledPlans) | type | ×0 | ×0 | The ended plans that are not loaded, by id. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:28` |
| [`isParked`](#interface-isParked) | constant | ×0 | ×0 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:64` |
| [`waitLabel`](#interface-waitLabel) | function | ×0 | ×0 | Names a parked plan first; null without an open link. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:372-378` |

<a id="interface-shortTitle"></a>

**`shortTitle`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:363-367` · function · ×8 files · ×11 uses

```ts
export function shortTitle({ kind, title }: Pick<WorkNode, "kind" | "title">): string
```

`plan/wave: feat(scope): what` is `What`.

<a id="interface-StateLook"></a>

**`StateLook`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:182` · interface · ×7 files · ×19 uses

```ts
export interface StateLook
```

<a id="interface-StateTone"></a>

**`StateTone`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:181` · type · ×6 files · ×12 uses

```ts
export type StateTone
```

`owner`: the owner has to decide. `blocked`: does not go on by itself.

<a id="interface-NodeFacts"></a>

**`NodeFacts`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:219-245` · interface · ×5 files · ×10 uses

```ts
export interface NodeFacts
```

What is known of a node beside `work`; times in ms since the epoch, null while unknown.

<a id="interface-nodeLook"></a>

**`nodeLook`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:423-431` · function · ×4 files · ×8 uses

```ts
export function nodeLook(node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): StateLook
```

A node's state in words and tone, which the raw `state` does not give.

- Running work reads by its phase, where known, and as waiting while all it has left waits
- A node stuck only behind another blocked one waits
- A draft plan needs the owner only while a decision of his is open on it

<a id="interface-progressLabel"></a>

**`progressLabel`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:482` · constant · ×4 files · ×6 uses

```ts
export const progressLabel
```

<a id="interface-cardSummary"></a>

**`cardSummary`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:393-409` · function · ×3 files · ×3 uses

```ts
export function cardSummary(
  node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>, nodeById: ReadonlyMap<string, WorkNode>,
): CardSummary
```

<a id="interface-GraphCard"></a>

**`GraphCard`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:12` · interface · ×2 files · ×2 uses

```ts
export interface GraphCard
```

`isAwaitingPart`: opened, but drawn closed until its plan is loaded.

<a id="interface-WorkAgent"></a>

**`WorkAgent`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:210-214` · interface · ×2 files · ×3 uses

```ts
export interface WorkAgent extends AgentEntry
```

<a id="interface-partingPaths"></a>

**`partingPaths`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:84-93` · function · ×2 files · ×2 uses

```ts
export function partingPaths<Item extends Nested>(
  { source, target }: { source: string; target: string }, itemById: ReadonlyMap<string, Item>,
): { parent: string | null; sourcePath: Item[]; targetPath: Item[] }
```

The paths to both ends of a connection from where they part: their first items are siblings, held by `parent`.

<a id="interface-pathTo"></a>

**`pathTo`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:77-81` · function · ×2 files · ×3 uses

```ts
export function pathTo<Item extends Nested>(id: string | null, itemById: ReadonlyMap<string, Item>): Item[]
```

The item and all that hold it, the outermost first.

<a id="interface-runningTime"></a>

**`runningTime`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:475-480` · function · ×2 files · ×2 uses

```ts
export function runningTime(node: WorkNode, facts: NodeFacts | undefined, nowMs: number): string | null
```

How long the work runs or ran, null while unknown. In finished words, as `CardSummary`.

<a id="interface-CardSummary"></a>

**`CardSummary`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:381-389` · interface · ×1 files · ×5 uses

```ts
export interface CardSummary
```

In finished words: two equal summaries look the same.

<a id="interface-GraphChain"></a>

**`GraphChain`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:131` · interface · ×1 files · ×2 uses

```ts
export interface GraphChain
```

<a id="interface-GraphRelation"></a>

**`GraphRelation`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:161` · interface · ×1 files · ×1 uses

```ts
export interface GraphRelation
```

`otherPlan` is null when `node` lies in the asked node's own plan or is a plan itself.

<a id="interface-NodeIssue"></a>

**`NodeIssue`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:216` · interface · ×1 files · ×2 uses

```ts
export interface NodeIssue
```

`decision`: waits for the owner. `blocked`: stuck, and itself the cause.

<a id="interface-PlanCount"></a>

**`PlanCount`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:484` · interface · ×1 files · ×1 uses

```ts
export interface PlanCount
```

<a id="interface-Progress"></a>

**`Progress`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:246` · interface · ×1 files · ×2 uses

```ts
export interface Progress
```

<a id="interface-VisibleGraph"></a>

**`VisibleGraph`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:18` · interface · ×1 files · ×1 uses

```ts
export interface VisibleGraph
```

The counts are of the plans a switch hides or reveals, the same in both its positions.

<a id="interface-blockersOf"></a>

**`blockersOf`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:440-449` · function · ×1 files · ×1 uses

```ts
export function blockersOf(work: WorkGraph, node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): WorkNode[]
```

The blocked nodes that hold up a node stuck only behind others, over any number of nodes between; none for any other node.

<a id="interface-capitalized"></a>

**`capitalized`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:369` · constant · ×1 files · ×1 uses

```ts
export const capitalized
```

<a id="interface-chainOf"></a>

**`chainOf`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:137-158` · function · ×1 files · ×1 uses

```ts
export function chainOf(graph: VisibleGraph, id: string): GraphChain
```

What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents.
A connection of a card's contents counts as the card's too.

<a id="interface-nodeFacts"></a>

**`nodeFacts`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:250-294` · function · ×1 files · ×1 uses

```ts
export function nodeFacts(
  work: WorkGraph, graphNodes: readonly BrainstormGraphNode[], decisionsByNodeId: ReadonlyMap<string, readonly DecisionItem[]> = NO_DECISIONS,
  settledPlans: SettledPlans = NO_SETTLED_PLANS,
): ReadonlyMap<string, NodeFacts>
```

<a id="interface-planCounts"></a>

**`planCounts`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:500-509` · function · ×1 files · ×1 uses

```ts
export function planCounts(work: WorkGraph, shownPlanIds: ReadonlySet<string>, factsById = NO_FACTS): PlanCount[]
```

Counts each shown plan that is neither ended nor parked once, by what it needs most.

<a id="interface-reachableFrom"></a>

**`reachableFrom`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:512-517` · function · ×1 files · ×1 uses

```ts
export function reachableFrom(startId: string, nextIds: (id: string) => string[]): Set<string>
```

`startId` and every id reached from it over `nextIds`.

<a id="interface-relationsOf"></a>

**`relationsOf`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:164-178` · function · ×1 files · ×1 uses

```ts
export function relationsOf(work: WorkGraph, id: string): { waitsFor: GraphRelation[]; neededBy: GraphRelation[] }
```

A node's direct links in both directions, also to plans not shown.

<a id="interface-roleLabels"></a>

**`roleLabels`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:471-472` · constant · ×1 files · ×1 uses

```ts
export const roleLabels
```

<a id="interface-stateLook"></a>

**`stateLook`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:197-199` · function · ×1 files · ×1 uses

```ts
export function stateLook(state: string): StateLook
```

A state's words and tone; a newer factory's unknown state is shown as its own text.

<a id="interface-visibleGraph"></a>

**`visibleGraph`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:35-59` · function · ×1 files · ×1 uses

```ts
export function visibleGraph(work: WorkGraph, view: GraphView): VisibleGraph
```

A parent comes before its children, siblings keep the order of `work.nodes`, ended plans come last.

<a id="interface-GraphConnection"></a>

**`GraphConnection`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:14-16` · interface · ×0 files · ×0 uses

```ts
export interface GraphConnection
```

`source` is the dependency of `target`; `parent` is the innermost card that holds both.

<a id="interface-GraphView"></a>

**`GraphView`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:19-26` · interface · ×0 files · ×0 uses

```ts
export interface GraphView
```

<a id="interface-SettledPlans"></a>

**`SettledPlans`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:28` · type · ×0 files · ×0 uses

```ts
export type SettledPlans
```

The ended plans that are not loaded, by id.

<a id="interface-isParked"></a>

**`isParked`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:64` · constant · ×0 files · ×0 uses

```ts
export const isParked
```

<a id="interface-waitLabel"></a>

**`waitLabel`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:372-378` · function · ×0 files · ×0 uses

```ts
export function waitLabel(node: WorkNode, nodeById: ReadonlyMap<string, WorkNode>): string | null
```

Names a parked plan first; null without an open link.
