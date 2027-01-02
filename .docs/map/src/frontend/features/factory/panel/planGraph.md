# `src/frontend/features/factory/panel/planGraph`

The factory panel's graph of plans, waves and tasks, showing what waits for what, with details for each card.

It draws the agent factory's work as a picture: plans run left to right by their dependencies, and a card opens in place to show what it holds. The factory panel hands it the work graph (plans, waves, tasks and their links) and the user's open decisions, which can be answered from the selected card's details.

The panel loads the graph through LazyPlanGraph.ts when it is first shown; PlanGraph.tsx then keeps the selection, runs changes of a plan and puts the details beside or below the drawing. For the drawing, planGraphModel.ts picks the visible cards and their words, planGraphLayout.ts places them from fixed sizes, planGraphCrossings.ts splits connections at the borders of open cards, and the shared diagram parts route and draw. What is open and which switches are on stays in memory of the mounted PlanGraphSurface.tsx, so a new answer of the factory closes nothing; a failed load of an ended plan is told on its card and can be retried.

## Boundaries

- Code outside imports the graph through LazyPlanGraph.ts: a static import would pull the diagram libraries into the panel's bundle (LazyPlanGraph.ts)
- Parents, dependencies and states are taken from the work graph as given, not derived from other parts of the factory's answer (planGraphModel.ts)

## Where to change

- What a card, a count or a detail says, or the tone it has: `src/frontend/features/factory/panel/planGraph/planGraphModel.ts`
- What opens or comes into view on a selection, and how the camera holds a card: `src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`
- Show more on a card, or change its size or number of text lines: `src/frontend/features/factory/panel/planGraph/PlanGraphCard.tsx`, `src/frontend/features/factory/panel/planGraph/planGraphLayout.ts`
- How connections run into or out of an open card: `src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`
- Answering decisions or changing a plan from the selected card: `src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`, `src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`

## Parent

- [`src/frontend/features/factory/panel/`](../panel.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`LazyPlanGraph.ts`](planGraph/LazyPlanGraph.ts.md)           | Loads the factory panel's plan graph only when it is first shown, and only in the browser. |
| [`PlanGraph.tsx`](planGraph/PlanGraph.tsx.md)                 | The graph of plans, waves and tasks as one component that fills its parent's box and reports the pressed card. |
| [`PlanGraphCard.tsx`](planGraph/PlanGraphCard.tsx.md)         | Draws one card of the plan graph: a plan, wave or task with its state, title, what goes on in it, progress and figures. |
| [`PlanGraphSurface.tsx`](planGraph/PlanGraphSurface.tsx.md)   | The plan graph's drawing: shows plans left to right, opens them in place, highlights what a card depends on |
| [`StateDot.tsx`](planGraph/StateDot.tsx.md)                   | The coloured state mark of the plan graph, with a distinct shape or sign per state |
| [`planGraphCrossings.ts`](planGraph/planGraphCrossings.ts.md) | Lets plan graph connections cross the borders of open cards by routing them in pieces and joining the routes |
| [`planGraphLayout.ts`](planGraph/planGraphLayout.ts.md)       | Computes where each card of the plan graph lies: dependencies run left to right, an open card frames its contents. |
| [`planGraphModel.ts`](planGraph/planGraphModel.ts.md)         | Turns the factory's work graph into the plan graph's cards, connections, facts and words |

## Imports from

- [`src/frontend/components/diagram/`](../../../components/diagram.md)
- [`src/frontend/components/ui/`](../../../components/ui.md)
- [`src/frontend/features/factory/panel/`](../panel.md)
- [`src/frontend/hooks/`](../../../hooks.md)
- [`src/frontend/lib/`](../../../lib.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../../../lib/factory-answers.md)

## Imported by

- [`src/frontend/features/factory/panel/`](../panel.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StateLook`](planGraph/planGraphModel.ts.md#interface-StateLook) | interface | ×7 | ×19 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:182` |
| [`shortTitle`](planGraph/planGraphModel.ts.md#interface-shortTitle) | function | ×7 | ×10 | `plan/wave: feat(scope): what` is `What`. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:363-367` |
| [`StateDot`](planGraph/StateDot.tsx.md#interface-StateDot) | function | ×6 | ×8 | `label` says the state where no text beside the dot does. | `src/frontend/features/factory/panel/planGraph/StateDot.tsx:18-23` |
| [`StateTone`](planGraph/planGraphModel.ts.md#interface-StateTone) | type | ×4 | ×5 | `owner`: the owner has to decide. `blocked`: does not go on by itself. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:181` |
| [`nodeLook`](planGraph/planGraphModel.ts.md#interface-nodeLook) | function | ×4 | ×8 | A node's state in words and tone, which the raw `state` does not give. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:423-431` |
| [`NodeFacts`](planGraph/planGraphModel.ts.md#interface-NodeFacts) | interface | ×3 | ×8 | What is known of a node beside `work`; times in ms since the epoch, null while unknown. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:219-245` |
| [`progressLabel`](planGraph/planGraphModel.ts.md#interface-progressLabel) | constant | ×3 | ×4 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:482` |
| [`WorkAgent`](planGraph/planGraphModel.ts.md#interface-WorkAgent) | interface | ×2 | ×3 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:210-214` |
| [`cardSummary`](planGraph/planGraphModel.ts.md#interface-cardSummary) | function | ×2 | ×2 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:393-409` |
| [`GraphRelation`](planGraph/planGraphModel.ts.md#interface-GraphRelation) | interface | ×1 | ×1 | `otherPlan` is null when `node` lies in the asked node's own plan or is a plan itself. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:161` |
| [`LazyPlanGraph`](planGraph/LazyPlanGraph.ts.md#interface-LazyPlanGraph) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts:6-9` |
| [`NodeIssue`](planGraph/planGraphModel.ts.md#interface-NodeIssue) | interface | ×1 | ×2 | `decision`: waits for the owner. `blocked`: stuck, and itself the cause. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:216` |
| [`Progress`](planGraph/planGraphModel.ts.md#interface-Progress) | interface | ×1 | ×2 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:246` |
| [`blockersOf`](planGraph/planGraphModel.ts.md#interface-blockersOf) | function | ×1 | ×1 | The blocked nodes that hold up a node stuck only behind others, over any number of nodes between; none for any other… | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:440-449` |
| [`capitalized`](planGraph/planGraphModel.ts.md#interface-capitalized) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:369` |
| [`nodeFacts`](planGraph/planGraphModel.ts.md#interface-nodeFacts) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:250-294` |
| [`pathTo`](planGraph/planGraphModel.ts.md#interface-pathTo) | function | ×1 | ×1 | The item and all that hold it, the outermost first. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:77-81` |
| [`relationsOf`](planGraph/planGraphModel.ts.md#interface-relationsOf) | function | ×1 | ×1 | A node's direct links in both directions, also to plans not shown. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:164-178` |
| [`roleLabels`](planGraph/planGraphModel.ts.md#interface-roleLabels) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:471-472` |
| [`runningTime`](planGraph/planGraphModel.ts.md#interface-runningTime) | function | ×1 | ×1 | How long the work runs or ran, null while unknown. In finished words, as `CardSummary`. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:475-480` |
| [`stateLook`](planGraph/planGraphModel.ts.md#interface-stateLook) | function | ×1 | ×1 | A state's words and tone; a newer factory's unknown state is shown as its own text. | `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:197-199` |

**`StateLook`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:182` · interface · ×7 files · ×19 uses

```ts
export interface StateLook
```

**`shortTitle`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:363-367` · function · ×7 files · ×10 uses

```ts
export function shortTitle({ kind, title }: Pick<WorkNode, "kind" | "title">): string
```

`plan/wave: feat(scope): what` is `What`.

**`StateDot`** · `src/frontend/features/factory/panel/planGraph/StateDot.tsx:18-23` · function · ×6 files · ×8 uses

```tsx
export function StateDot({ tone, label, className }: { tone: StateTone; label?: string; className?: string })
```

`label` says the state where no text beside the dot does.

**`StateTone`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:181` · type · ×4 files · ×5 uses

```ts
export type StateTone
```

`owner`: the owner has to decide. `blocked`: does not go on by itself.

**`nodeLook`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:423-431` · function · ×4 files · ×8 uses

```ts
export function nodeLook(node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): StateLook
```

A node's state in words and tone, which the raw `state` does not give.

- Running work reads by its phase, where known, and as waiting while all it has left waits
- A node stuck only behind another blocked one waits
- A draft plan needs the owner only while a decision of his is open on it

**`NodeFacts`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:219-245` · interface · ×3 files · ×8 uses

```ts
export interface NodeFacts
```

What is known of a node beside `work`; times in ms since the epoch, null while unknown.

**`progressLabel`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:482` · constant · ×3 files · ×4 uses

```ts
export const progressLabel
```

**`WorkAgent`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:210-214` · interface · ×2 files · ×3 uses

```ts
export interface WorkAgent extends AgentEntry
```

**`cardSummary`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:393-409` · function · ×2 files · ×2 uses

```ts
export function cardSummary(
  node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>, nodeById: ReadonlyMap<string, WorkNode>,
): CardSummary
```

**`GraphRelation`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:161` · interface · ×1 files · ×1 uses

```ts
export interface GraphRelation
```

`otherPlan` is null when `node` lies in the asked node's own plan or is a plan itself.

**`LazyPlanGraph`** · `src/frontend/features/factory/panel/planGraph/LazyPlanGraph.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyPlanGraph
```

**`NodeIssue`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:216` · interface · ×1 files · ×2 uses

```ts
export interface NodeIssue
```

`decision`: waits for the owner. `blocked`: stuck, and itself the cause.

**`Progress`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:246` · interface · ×1 files · ×2 uses

```ts
export interface Progress
```

**`blockersOf`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:440-449` · function · ×1 files · ×1 uses

```ts
export function blockersOf(work: WorkGraph, node: WorkNode, factsById: ReadonlyMap<string, NodeFacts>): WorkNode[]
```

The blocked nodes that hold up a node stuck only behind others, over any number of nodes between; none for any other node.

**`capitalized`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:369` · constant · ×1 files · ×1 uses

```ts
export const capitalized
```

**`nodeFacts`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:250-294` · function · ×1 files · ×1 uses

```ts
export function nodeFacts(
  work: WorkGraph, graphNodes: readonly BrainstormGraphNode[], decisionsByNodeId: ReadonlyMap<string, readonly DecisionItem[]> = NO_DECISIONS,
  settledPlans: SettledPlans = NO_SETTLED_PLANS,
): ReadonlyMap<string, NodeFacts>
```

**`pathTo`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:77-81` · function · ×1 files · ×1 uses

```ts
export function pathTo<Item extends Nested>(id: string | null, itemById: ReadonlyMap<string, Item>): Item[]
```

The item and all that hold it, the outermost first.

**`relationsOf`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:164-178` · function · ×1 files · ×1 uses

```ts
export function relationsOf(work: WorkGraph, id: string): { waitsFor: GraphRelation[]; neededBy: GraphRelation[] }
```

A node's direct links in both directions, also to plans not shown.

**`roleLabels`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:471-472` · constant · ×1 files · ×1 uses

```ts
export const roleLabels
```

**`runningTime`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:475-480` · function · ×1 files · ×1 uses

```ts
export function runningTime(node: WorkNode, facts: NodeFacts | undefined, nowMs: number): string | null
```

How long the work runs or ran, null while unknown. In finished words, as `CardSummary`.

**`stateLook`** · `src/frontend/features/factory/panel/planGraph/planGraphModel.ts:197-199` · function · ×1 files · ×1 uses

```ts
export function stateLook(state: string): StateLook
```

A state's words and tone; a newer factory's unknown state is shown as its own text.
