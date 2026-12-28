# `src/frontend/features/factory/panel/brainstormOverview.ts`

The model of the factory overview: every idea and plan of a brainstorm as a card in one section

Consumes:
- The `brainstorm.get` answer: record logs, graph, work graph and settled figures of ended plans

Provides:
- The sections with their cards, each with questions, decisions, agents, specifications and tree

Facts:
- A card's agents, chain and tree are built on first read, because most cards of a long brainstorm stay closed
- A cancelled plan is in the parked section whatever waits on it

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/planTree.ts`](planTree.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory/panel/decisionsByNodeId.ts`](decisionsByNodeId.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OverviewCard`](#interface-OverviewCard) | type | ×5 | ×15 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:129` |
| [`PlanCard`](#interface-PlanCard) | interface | ×4 | ×10 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:98-128` |
| [`QuestionLine`](#interface-QuestionLine) | interface | ×4 | ×8 | answers: the decisions whose `from` names the question directly; empty = open question. ideaIds: ids of the idea… | `src/frontend/features/factory/panel/brainstormOverview.ts:42` |
| [`AgentEntry`](#interface-AgentEntry) | interface | ×3 | ×5 | An agent node as its row shows it (contract agent-window); `handle` opens its window. tier null also for a tier the… | `src/frontend/features/factory/panel/brainstormOverview.ts:46-48` |
| [`IdeaCard`](#interface-IdeaCard) | interface | ×2 | ×4 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:89-97` |
| [`OverviewDot`](#interface-OverviewDot) | type | ×2 | ×8 | done green, notYet grey, working blue, landing yellow (in review or merging), blocked danger; needsYou bright ink, set… | `src/frontend/features/factory/panel/brainstormOverview.ts:36` |
| [`OverviewSection`](#interface-OverviewSection) | interface | ×2 | ×3 | title: "Needs you" \| "Building" \| "Ideas" \| "Landed" \| "Parked"; isOpenAtFirst false for landed and parked only. | `src/frontend/features/factory/panel/brainstormOverview.ts:33` |
| [`SpecificationLine`](#interface-SpecificationLine) | interface | ×2 | ×5 | repo: directory name (last path segment) of `specification.repo`, or of the brainstorm's repo when empty stage: one… | `src/frontend/features/factory/panel/brainstormOverview.ts:59-62` |
| [`brainstormOverview`](#interface-brainstormOverview) | function | ×2 | ×2 | The Brainstorm tab's sections, non-empty ones only, in OVERVIEW_SECTIONS order; ideas before plans on equal priority. | `src/frontend/features/factory/panel/brainstormOverview.ts:515-630` |
| [`isOwnedBy`](#interface-isOwnedBy) | constant | ×2 | ×3 | Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none. | `src/frontend/features/factory/panel/brainstormOverview.ts:132-133` |
| [`CardReference`](#interface-CardReference) | interface | ×1 | ×1 | A card another card refers to (idea &lt;-> plan); `id` is the referred card's id. | `src/frontend/features/factory/panel/brainstormOverview.ts:44` |
| [`OVERVIEW_SECTIONS`](#interface-OVERVIEW_SECTIONS) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:30` |
| [`OverviewSectionKey`](#interface-OverviewSectionKey) | type | ×1 | ×4 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:31` |
| [`TaskLine`](#interface-TaskLine) | interface | ×1 | ×1 | A fast-lane task an idea led to, or a task of a specification's wave; agents: its own, graph order. | `src/frontend/features/factory/panel/brainstormOverview.ts:50` |
| [`WaveLine`](#interface-WaveLine) | interface | ×1 | ×1 | A wave of a specification: its stage and its tasks, graph order. | `src/frontend/features/factory/panel/brainstormOverview.ts:52` |
| [`agentEntry`](#interface-agentEntry) | function | ×1 | ×1 | An agent node as its row's entry; none for a node without its agent's data. | `src/frontend/features/factory/panel/brainstormOverview.ts:368-372` |
| [`emptySection`](#interface-emptySection) | constant | ×1 | ×1 | The section `key` without cards, for a list that adds cards of its own to it. | `src/frontend/features/factory/panel/brainstormOverview.ts:141-142` |
| [`ChainGroup`](#interface-ChainGroup) | interface | ×0 | ×0 | One idea of a plan's chain with the chain records filed under it; idea null for the records reaching no chain idea.… | `src/frontend/features/factory/panel/brainstormOverview.ts:68-73` |
| [`ParkAction`](#interface-ParkAction) | type | ×0 | ×0 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:87` |

<a id="interface-OverviewCard"></a>

**`OverviewCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:129` · type · ×5 files · ×15 uses

```ts
export type OverviewCard
```

<a id="interface-PlanCard"></a>

**`PlanCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:98-128` · interface · ×4 files · ×10 uses

```ts
export interface PlanCard extends CardBase
```

<a id="interface-QuestionLine"></a>

**`QuestionLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:42` · interface · ×4 files · ×8 uses

```ts
export interface QuestionLine
```

answers: the decisions whose `from` names the question directly; empty = open question.
ideaIds: ids of the idea records in the question's reach, log order; what an answer's decision comes from beside the question.

<a id="interface-AgentEntry"></a>

**`AgentEntry`** · `src/frontend/features/factory/panel/brainstormOverview.ts:46-48` · interface · ×3 files · ×5 uses

```ts
export interface AgentEntry
```

An agent node as its row shows it (contract agent-window); `handle` opens its window. tier null also for a tier the frontend does not know.

<a id="interface-IdeaCard"></a>

**`IdeaCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:89-97` · interface · ×2 files · ×4 uses

```ts
export interface IdeaCard extends CardBase
```

<a id="interface-OverviewDot"></a>

**`OverviewDot`** · `src/frontend/features/factory/panel/brainstormOverview.ts:36` · type · ×2 files · ×8 uses

```ts
export type OverviewDot
```

done green, notYet grey, working blue, landing yellow (in review or merging), blocked danger; needsYou bright ink, set only on cards of the needsYou section.

<a id="interface-OverviewSection"></a>

**`OverviewSection`** · `src/frontend/features/factory/panel/brainstormOverview.ts:33` · interface · ×2 files · ×3 uses

```ts
export interface OverviewSection
```

title: "Needs you" | "Building" | "Ideas" | "Landed" | "Parked"; isOpenAtFirst false for landed and parked only.

<a id="interface-SpecificationLine"></a>

**`SpecificationLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:59-62` · interface · ×2 files · ×5 uses

```ts
export interface SpecificationLine
```

repo: directory name (last path segment) of `specification.repo`, or of the brainstorm's repo when empty
stage: one word for its waves' stage, "" when none applies or the plan is not loaded
detailStore: the plan store whose `plans.get` shows this specification's work; null while the plan has not started
waves: the specification's wave nodes, graph order; [] when none

<a id="interface-brainstormOverview"></a>

**`brainstormOverview`** · `src/frontend/features/factory/panel/brainstormOverview.ts:515-630` · function · ×2 files · ×2 uses

```ts
export function brainstormOverview(brainstorm: Brainstorm): OverviewSection[]
```

The Brainstorm tab's sections, non-empty ones only, in OVERVIEW_SECTIONS order; ideas before plans on equal priority.

<a id="interface-isOwnedBy"></a>

**`isOwnedBy`** · `src/frontend/features/factory/panel/brainstormOverview.ts:132-133` · constant · ×2 files · ×3 uses

```ts
export const isOwnedBy
```

Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none.

<a id="interface-CardReference"></a>

**`CardReference`** · `src/frontend/features/factory/panel/brainstormOverview.ts:44` · interface · ×1 files · ×1 uses

```ts
export interface CardReference
```

A card another card refers to (idea <-> plan); `id` is the referred card's id.

<a id="interface-OVERVIEW_SECTIONS"></a>

**`OVERVIEW_SECTIONS`** · `src/frontend/features/factory/panel/brainstormOverview.ts:30` · constant · ×1 files · ×1 uses

```ts
export const OVERVIEW_SECTIONS
```

<a id="interface-OverviewSectionKey"></a>

**`OverviewSectionKey`** · `src/frontend/features/factory/panel/brainstormOverview.ts:31` · type · ×1 files · ×4 uses

```ts
export type OverviewSectionKey
```

<a id="interface-TaskLine"></a>

**`TaskLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:50` · interface · ×1 files · ×1 uses

```ts
export interface TaskLine
```

A fast-lane task an idea led to, or a task of a specification's wave; agents: its own, graph order.

<a id="interface-WaveLine"></a>

**`WaveLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:52` · interface · ×1 files · ×1 uses

```ts
export interface WaveLine
```

A wave of a specification: its stage and its tasks, graph order.

<a id="interface-agentEntry"></a>

**`agentEntry`** · `src/frontend/features/factory/panel/brainstormOverview.ts:368-372` · function · ×1 files · ×1 uses

```ts
export function agentEntry(node: BrainstormGraphNode): AgentEntry[]
```

An agent node as its row's entry; none for a node without its agent's data.

<a id="interface-emptySection"></a>

**`emptySection`** · `src/frontend/features/factory/panel/brainstormOverview.ts:141-142` · constant · ×1 files · ×1 uses

```ts
export const emptySection
```

The section `key` without cards, for a list that adds cards of its own to it.

<a id="interface-ChainGroup"></a>

**`ChainGroup`** · `src/frontend/features/factory/panel/brainstormOverview.ts:68-73` · interface · ×0 files · ×0 uses

```ts
export interface ChainGroup
```

One idea of a plan's chain with the chain records filed under it; idea null for the records reaching no chain idea.
specifications: chain specifications of another plan (the plan's own are its lines).

<a id="interface-ParkAction"></a>

**`ParkAction`** · `src/frontend/features/factory/panel/brainstormOverview.ts:87` · type · ×0 files · ×0 uses

```ts
export type ParkAction
```
