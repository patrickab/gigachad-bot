# `src/frontend/features/factory/panel/brainstormOverview.ts`

The model of the factory overview: every idea and plan of a brainstorm as a card in one section

Consumes:
- The `brainstorm.get` answer: record logs, graph, work graph and settled figures of ended plans
- The plan tree model's status rules for plans, specifications, waves and tasks

Provides:
- The sections with their cards: idea cards with questions, decisions, plans, tasks and agents; plan cards with questions, specifications, chain (what the plan comes from) and tree
- The mapping of a tree status to a card's status dot, which the fast-lane cards use too

Facts:
- An idea card's agents, a task line's agents and a plan card's chain and tree are built on first read, because most cards of a long brainstorm stay closed
- A plan card carries no agent list or cost of its own
- A cancelled plan is in the parked section whatever waits on it
- A plan card in the needs-you section takes that dot and a parked one "not yet", whatever its specifications' work shows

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
| [`OverviewCard`](#interface-OverviewCard) | type | ×5 | ×15 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:102` |
| [`PlanCard`](#interface-PlanCard) | interface | ×4 | ×12 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:74-101` |
| [`QuestionLine`](#interface-QuestionLine) | interface | ×4 | ×8 | An open question has no `answers`. `ideaIds` are the ideas it belongs to, which an answer names beside the question. | `src/frontend/features/factory/panel/brainstormOverview.ts:23` |
| [`AgentEntry`](#interface-AgentEntry) | interface | ×3 | ×5 | `handle` opens the agent's page; `tier` is null also for one the frontend does not know. | `src/frontend/features/factory/panel/brainstormOverview.ts:27-29` |
| [`IdeaCard`](#interface-IdeaCard) | interface | ×2 | ×4 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:66-73` |
| [`OverviewDot`](#interface-OverviewDot) | type | ×2 | ×8 | `landing` is in review or merging; `needsYou` stands only on cards of that section. | `src/frontend/features/factory/panel/brainstormOverview.ts:20` |
| [`OverviewSection`](#interface-OverviewSection) | interface | ×2 | ×3 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:17` |
| [`SpecificationLine`](#interface-SpecificationLine) | interface | ×2 | ×5 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:33-43` |
| [`brainstormOverview`](#interface-brainstormOverview) | function | ×2 | ×2 | The sections that have cards, in OVERVIEW_SECTIONS order; a section's cards by priority, landed plans and then ideas by… | `src/frontend/features/factory/panel/brainstormOverview.ts:483-599` |
| [`isOwnedBy`](#interface-isOwnedBy) | constant | ×2 | ×3 | Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none. | `src/frontend/features/factory/panel/brainstormOverview.ts:105-106` |
| [`CardReference`](#interface-CardReference) | interface | ×1 | ×1 | An idea's or plan's card named on another card. | `src/frontend/features/factory/panel/brainstormOverview.ts:25` |
| [`OVERVIEW_SECTIONS`](#interface-OVERVIEW_SECTIONS) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:15` |
| [`OverviewSectionKey`](#interface-OverviewSectionKey) | type | ×1 | ×4 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:16` |
| [`TaskLine`](#interface-TaskLine) | interface | ×1 | ×1 | A fast-lane task an idea led to, or a task of a specification's wave. | `src/frontend/features/factory/panel/brainstormOverview.ts:31` |
| [`WaveLine`](#interface-WaveLine) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:32` |
| [`agentEntry`](#interface-agentEntry) | function | ×1 | ×1 | None for a node without its agent's data. | `src/frontend/features/factory/panel/brainstormOverview.ts:338-342` |
| [`emptySection`](#interface-emptySection) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:113-114` |
| [`ChainGroup`](#interface-ChainGroup) | interface | ×0 | ×0 | One idea a plan comes from with the records nearest to it; `idea` is null for the records that belong to none. | `src/frontend/features/factory/panel/brainstormOverview.ts:46-52` |
| [`ParkAction`](#interface-ParkAction) | type | ×0 | ×0 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:64` |

<a id="interface-OverviewCard"></a>

**`OverviewCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:102` · type · ×5 files · ×15 uses

```ts
export type OverviewCard
```

<a id="interface-PlanCard"></a>

**`PlanCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:74-101` · interface · ×4 files · ×12 uses

```ts
export interface PlanCard extends CardBase
```

<a id="interface-QuestionLine"></a>

**`QuestionLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:23` · interface · ×4 files · ×8 uses

```ts
export interface QuestionLine
```

An open question has no `answers`. `ideaIds` are the ideas it belongs to, which an answer names beside the question.

<a id="interface-AgentEntry"></a>

**`AgentEntry`** · `src/frontend/features/factory/panel/brainstormOverview.ts:27-29` · interface · ×3 files · ×5 uses

```ts
export interface AgentEntry
```

`handle` opens the agent's page; `tier` is null also for one the frontend does not know.

<a id="interface-IdeaCard"></a>

**`IdeaCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:66-73` · interface · ×2 files · ×4 uses

```ts
export interface IdeaCard extends CardBase
```

<a id="interface-OverviewDot"></a>

**`OverviewDot`** · `src/frontend/features/factory/panel/brainstormOverview.ts:20` · type · ×2 files · ×8 uses

```ts
export type OverviewDot
```

`landing` is in review or merging; `needsYou` stands only on cards of that section.

<a id="interface-OverviewSection"></a>

**`OverviewSection`** · `src/frontend/features/factory/panel/brainstormOverview.ts:17` · interface · ×2 files · ×3 uses

```ts
export interface OverviewSection
```

<a id="interface-SpecificationLine"></a>

**`SpecificationLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:33-43` · interface · ×2 files · ×5 uses

```ts
export interface SpecificationLine
```

<a id="interface-brainstormOverview"></a>

**`brainstormOverview`** · `src/frontend/features/factory/panel/brainstormOverview.ts:483-599` · function · ×2 files · ×2 uses

```ts
export function brainstormOverview(brainstorm: Brainstorm): OverviewSection[]
```

The sections that have cards, in OVERVIEW_SECTIONS order; a section's cards by priority, landed plans and then ideas by age, newest first.

<a id="interface-isOwnedBy"></a>

**`isOwnedBy`** · `src/frontend/features/factory/panel/brainstormOverview.ts:105-106` · constant · ×2 files · ×3 uses

```ts
export const isOwnedBy
```

Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none.

<a id="interface-CardReference"></a>

**`CardReference`** · `src/frontend/features/factory/panel/brainstormOverview.ts:25` · interface · ×1 files · ×1 uses

```ts
export interface CardReference
```

An idea's or plan's card named on another card.

<a id="interface-OVERVIEW_SECTIONS"></a>

**`OVERVIEW_SECTIONS`** · `src/frontend/features/factory/panel/brainstormOverview.ts:15` · constant · ×1 files · ×1 uses

```ts
export const OVERVIEW_SECTIONS
```

<a id="interface-OverviewSectionKey"></a>

**`OverviewSectionKey`** · `src/frontend/features/factory/panel/brainstormOverview.ts:16` · type · ×1 files · ×4 uses

```ts
export type OverviewSectionKey
```

<a id="interface-TaskLine"></a>

**`TaskLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:31` · interface · ×1 files · ×1 uses

```ts
export interface TaskLine
```

A fast-lane task an idea led to, or a task of a specification's wave.

<a id="interface-WaveLine"></a>

**`WaveLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:32` · interface · ×1 files · ×1 uses

```ts
export interface WaveLine
```

<a id="interface-agentEntry"></a>

**`agentEntry`** · `src/frontend/features/factory/panel/brainstormOverview.ts:338-342` · function · ×1 files · ×1 uses

```ts
export function agentEntry(node: BrainstormGraphNode): AgentEntry[]
```

None for a node without its agent's data.

<a id="interface-emptySection"></a>

**`emptySection`** · `src/frontend/features/factory/panel/brainstormOverview.ts:113-114` · constant · ×1 files · ×1 uses

```ts
export const emptySection
```

<a id="interface-ChainGroup"></a>

**`ChainGroup`** · `src/frontend/features/factory/panel/brainstormOverview.ts:46-52` · interface · ×0 files · ×0 uses

```ts
export interface ChainGroup
```

One idea a plan comes from with the records nearest to it; `idea` is null for the records that belong to none.

<a id="interface-ParkAction"></a>

**`ParkAction`** · `src/frontend/features/factory/panel/brainstormOverview.ts:64` · type · ×0 files · ×0 uses

```ts
export type ParkAction
```
