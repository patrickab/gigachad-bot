# `src/frontend/features/pi/planGraph/planGraphModel.ts`

The rules of the plan graph: which plans, waves and tasks are shown, what connects them, and how states are worded.

Keeps the decisions about the factory's work graph (its plans, waves and tasks with their dependencies) apart from the drawing. The graph's surface, cards and details strip only show what is answered here.

Consumes:
- The factory's work graph; parents, dependencies and states are taken from it as given

Provides:
- The visible cards and connections, each parent before its children
- The chain to highlight for a card: what it waits for and what waits for it, transitively, with their holders and contents
- A node's direct links both ways, also to plans not shown
- The plans a plan may still link to without closing a loop, and the link lines the factory accepts
- Words and a tone for each state

Invariants:
- A brainstorm can hold thousands of nodes: each function indexes once and stays linear in nodes and links
- The parent-before-child order of the cards is relied on by the layout and by the chain's single pass

Facts:
- Finished and cancelled plans are hidden by default, except those a shown plan still to start links to directly
- The count of ended plans is the same whether they are shown or hidden
- A connection is drawn only when both of its cards are visible, and counts as moving while its source runs
- Links to nodes missing from the work graph are left out of a node's relations
- A state unknown to this version is shown as its own text in a quiet tone
- A link's reason is collapsed to one line, since each link is one line `<id>: <reason>`

## Directory

- [`src/frontend/features/pi/planGraph/`](../planGraph.md)

## Imports

- [`src/frontend/lib/domain/workGraph.ts`](../../../lib/domain/workGraph.ts.md)

## Imported by

- [`src/frontend/features/pi/planGraph/PlanGraphCard.tsx`](PlanGraphCard.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphDetails.tsx`](PlanGraphDetails.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](PlanGraphSurface.tsx.md)
- [`src/frontend/features/pi/planGraph/StateDot.tsx`](StateDot.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StateTone`](#interface-StateTone) | type | ×2 | ×4 | `owner`: does not go on without the owner. | `src/frontend/features/pi/planGraph/planGraphModel.ts:102` |
| [`stateLook`](#interface-stateLook) | function | ×2 | ×2 | A state's words and tone; a newer factory's unknown state is shown as its own text. | `src/frontend/features/pi/planGraph/planGraphModel.ts:117-119` |
| [`GraphCard`](#interface-GraphCard) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:8` |
| [`GraphChain`](#interface-GraphChain) | interface | ×1 | ×2 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:59` |
| [`GraphRelation`](#interface-GraphRelation) | interface | ×1 | ×1 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:86` |
| [`VisibleGraph`](#interface-VisibleGraph) | interface | ×1 | ×2 | `endedPlanCount`: the plans the ended switch hides or reveals, the same number in both positions. | `src/frontend/features/pi/planGraph/planGraphModel.ts:14` |
| [`chainOf`](#interface-chainOf) | function | ×1 | ×1 | What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents. | `src/frontend/features/pi/planGraph/planGraphModel.ts:66-84` |
| [`linkCandidates`](#interface-linkCandidates) | function | ×1 | ×1 | The plans `planId` may still link to without closing a loop. | `src/frontend/features/pi/planGraph/planGraphModel.ts:122-129` |
| [`linkLines`](#interface-linkLines) | function | ×1 | ×1 | A plan's `after` lines (contract plan-links): `&lt;id>` or `&lt;id>: &lt;reason>`. | `src/frontend/features/pi/planGraph/planGraphModel.ts:132-137` |
| [`relationsOf`](#interface-relationsOf) | function | ×1 | ×1 | A node's direct links in both directions, over the whole `work`, also plans not shown. | `src/frontend/features/pi/planGraph/planGraphModel.ts:89-97` |
| [`visibleGraph`](#interface-visibleGraph) | function | ×1 | ×1 | The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`. | `src/frontend/features/pi/planGraph/planGraphModel.ts:21-37` |
| [`GraphConnection`](#interface-GraphConnection) | interface | ×0 | ×0 | Runs from the dependency (`source`) to the node waiting for it (`target`); `parent` holds both. | `src/frontend/features/pi/planGraph/planGraphModel.ts:10-12` |
| [`GraphView`](#interface-GraphView) | interface | ×0 | ×0 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:15` |
| [`StateLook`](#interface-StateLook) | interface | ×0 | ×0 |  | `src/frontend/features/pi/planGraph/planGraphModel.ts:103` |

<a id="interface-StateTone"></a>

**`StateTone`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:102` · type · ×2 files · ×4 uses

```ts
export type StateTone
```

`owner`: does not go on without the owner.

<a id="interface-stateLook"></a>

**`stateLook`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:117-119` · function · ×2 files · ×2 uses

```ts
export function stateLook(state: string): StateLook
```

A state's words and tone; a newer factory's unknown state is shown as its own text.

<a id="interface-GraphCard"></a>

**`GraphCard`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:8` · interface · ×1 files · ×1 uses

```ts
export interface GraphCard
```

<a id="interface-GraphChain"></a>

**`GraphChain`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:59` · interface · ×1 files · ×2 uses

```ts
export interface GraphChain
```

<a id="interface-GraphRelation"></a>

**`GraphRelation`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:86` · interface · ×1 files · ×1 uses

```ts
export interface GraphRelation
```

<a id="interface-VisibleGraph"></a>

**`VisibleGraph`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:14` · interface · ×1 files · ×2 uses

```ts
export interface VisibleGraph
```

`endedPlanCount`: the plans the ended switch hides or reveals, the same number in both positions.

<a id="interface-chainOf"></a>

**`chainOf`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:66-84` · function · ×1 files · ×1 uses

```ts
export function chainOf(graph: VisibleGraph, id: string): GraphChain
```

What to highlight for a card: all it waits for and all that waits for it, transitively, with their holders and contents.

Its connections are only those on a path through the card. Empty for an id without a visible card.

<a id="interface-linkCandidates"></a>

**`linkCandidates`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:122-129` · function · ×1 files · ×1 uses

```ts
export function linkCandidates(work: WorkGraph, planId: string): WorkNode[]
```

The plans `planId` may still link to without closing a loop.

<a id="interface-linkLines"></a>

**`linkLines`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:132-137` · function · ×1 files · ×1 uses

```ts
export function linkLines(links: readonly Pick<WorkLink, "id" | "reason">[]): string[]
```

A plan's `after` lines (contract plan-links): `<id>` or `<id>: <reason>`.

<a id="interface-relationsOf"></a>

**`relationsOf`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:89-97` · function · ×1 files · ×1 uses

```ts
export function relationsOf(work: WorkGraph, id: string): { waitsFor: GraphRelation[]; neededBy: GraphRelation[] }
```

A node's direct links in both directions, over the whole `work`, also plans not shown.

<a id="interface-visibleGraph"></a>

**`visibleGraph`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:21-37` · function · ×1 files · ×1 uses

```ts
export function visibleGraph(work: WorkGraph, view: GraphView): VisibleGraph
```

The cards and connections to draw; a parent comes before its children, siblings keep the order of `work.nodes`.

<a id="interface-GraphConnection"></a>

**`GraphConnection`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:10-12` · interface · ×0 files · ×0 uses

```ts
export interface GraphConnection
```

Runs from the dependency (`source`) to the node waiting for it (`target`); `parent` holds both.

<a id="interface-GraphView"></a>

**`GraphView`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:15` · interface · ×0 files · ×0 uses

```ts
export interface GraphView
```

<a id="interface-StateLook"></a>

**`StateLook`** · `src/frontend/features/pi/planGraph/planGraphModel.ts:103` · interface · ×0 files · ×0 uses

```ts
export interface StateLook
```
