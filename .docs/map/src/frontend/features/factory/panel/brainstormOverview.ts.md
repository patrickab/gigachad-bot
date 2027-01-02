# `src/frontend/features/factory/panel/brainstormOverview.ts`

The model of the factory overview: every idea and plan of a brainstorm as a card in one section.

Consumes:
- The `brainstorm.get` answer: record logs, graph, work graph and settled figures of ended plans
- The work graph's node states, which place a plan and give it its look
- The looks of records no work node speaks for, and of tasks outside a wave

Provides:
- The sections with their cards: idea cards with questions, decisions, plans and tasks; plan cards with questions, specifications, chain (what the plan comes from), points and feedback

Facts:
- A task line's agents and a plan card's chain are built on first read, because most cards of a long brainstorm stay closed
- A card's own `look` says whether it waits for the owner, else its record's state; what shows a plan draws `workLook` (planGoals.ts) instead
- A cancelled or parked plan is in the parked section
- A started plan counts as building while its work runs, is stuck, or waits with a goal already merged; a plan whose start was refused is not building
- A plan that waits for an answer or an approval takes the needs-you look; a parked one does not for its open questions
- Records without their graph node are skipped

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/planStatus.ts`](planStatus.ts.md)
- [`src/frontend/features/factory/panel/taskLook.ts`](taskLook.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](BrainstormRecords.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/FactoryTree.tsx`](FactoryTree.tsx.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/factory/panel/decisionsByNodeId.ts`](decisionsByNodeId.ts.md)
- [`src/frontend/features/factory/panel/factoryList.ts`](factoryList.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/factory/panel/planGoals.ts`](planGoals.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/planStatus.ts`](planStatus.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanCard`](#interface-PlanCard) | interface | ×8 | ×16 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:72-95` |
| [`OverviewCard`](#interface-OverviewCard) | type | ×6 | ×12 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:96` |
| [`QuestionLine`](#interface-QuestionLine) | interface | ×4 | ×9 | An open question has no `answers`. `ideaIds` are the ideas it belongs to, which an answer names beside the question. | `src/frontend/features/factory/panel/brainstormOverview.ts:25` |
| [`AgentEntry`](#interface-AgentEntry) | interface | ×3 | ×3 | `handle` opens the agent's page; `tier` is null also for one the frontend does not know. | `src/frontend/features/factory/panel/brainstormOverview.ts:29-31` |
| [`IdeaCard`](#interface-IdeaCard) | interface | ×3 | ×4 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:64-71` |
| [`CardReference`](#interface-CardReference) | interface | ×2 | ×2 | An idea's or plan's card named on another card. Its `look` lacks what the work says, see `workLook`. | `src/frontend/features/factory/panel/brainstormOverview.ts:27` |
| [`OverviewSection`](#interface-OverviewSection) | interface | ×2 | ×2 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:19` |
| [`SpecificationLine`](#interface-SpecificationLine) | interface | ×2 | ×7 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:34-42` |
| [`isAwaitingApproval`](#interface-isAwaitingApproval) | constant | ×2 | ×2 | A draft without goals has nothing to approve yet. | `src/frontend/features/factory/panel/brainstormOverview.ts:244-245` |
| [`isOwnedBy`](#interface-isOwnedBy) | constant | ×2 | ×2 | Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none. | `src/frontend/features/factory/panel/brainstormOverview.ts:99-100` |
| [`NEEDS_YOU_LOOK`](#interface-NEEDS_YOU_LOOK) | constant | ×1 | ×1 | An idea or plan that waits for the owner's answer or approval. | `src/frontend/features/factory/panel/brainstormOverview.ts:22` |
| [`OverviewSectionKey`](#interface-OverviewSectionKey) | type | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:18` |
| [`TaskLine`](#interface-TaskLine) | interface | ×1 | ×1 | A fast-lane task an idea led to. | `src/frontend/features/factory/panel/brainstormOverview.ts:33` |
| [`brainstormOverview`](#interface-brainstormOverview) | function | ×1 | ×1 | The sections that have cards, in OVERVIEW_SECTIONS order; a section's cards by priority. | `src/frontend/features/factory/panel/brainstormOverview.ts:364-468` |
| [`OVERVIEW_SECTIONS`](#interface-OVERVIEW_SECTIONS) | constant | ×0 | ×0 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:17` |
| [`ParkAction`](#interface-ParkAction) | type | ×0 | ×0 |  | `src/frontend/features/factory/panel/brainstormOverview.ts:62` |
| [`PlanChain`](#interface-PlanChain) | interface | ×0 | ×0 | What a plan comes from beside its ideas: each record once, in log order. | `src/frontend/features/factory/panel/brainstormOverview.ts:45-51` |

<a id="interface-PlanCard"></a>

**`PlanCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:72-95` · interface · ×8 files · ×16 uses

```ts
export interface PlanCard extends CardBase
```

<a id="interface-OverviewCard"></a>

**`OverviewCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:96` · type · ×6 files · ×12 uses

```ts
export type OverviewCard
```

<a id="interface-QuestionLine"></a>

**`QuestionLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:25` · interface · ×4 files · ×9 uses

```ts
export interface QuestionLine
```

An open question has no `answers`. `ideaIds` are the ideas it belongs to, which an answer names beside the question.

<a id="interface-AgentEntry"></a>

**`AgentEntry`** · `src/frontend/features/factory/panel/brainstormOverview.ts:29-31` · interface · ×3 files · ×3 uses

```ts
export interface AgentEntry
```

`handle` opens the agent's page; `tier` is null also for one the frontend does not know.

<a id="interface-IdeaCard"></a>

**`IdeaCard`** · `src/frontend/features/factory/panel/brainstormOverview.ts:64-71` · interface · ×3 files · ×4 uses

```ts
export interface IdeaCard extends CardBase
```

<a id="interface-CardReference"></a>

**`CardReference`** · `src/frontend/features/factory/panel/brainstormOverview.ts:27` · interface · ×2 files · ×2 uses

```ts
export interface CardReference
```

An idea's or plan's card named on another card. Its `look` lacks what the work says, see `workLook`.

<a id="interface-OverviewSection"></a>

**`OverviewSection`** · `src/frontend/features/factory/panel/brainstormOverview.ts:19` · interface · ×2 files · ×2 uses

```ts
export interface OverviewSection
```

<a id="interface-SpecificationLine"></a>

**`SpecificationLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:34-42` · interface · ×2 files · ×7 uses

```ts
export interface SpecificationLine
```

<a id="interface-isAwaitingApproval"></a>

**`isAwaitingApproval`** · `src/frontend/features/factory/panel/brainstormOverview.ts:244-245` · constant · ×2 files · ×2 uses

```ts
export const isAwaitingApproval
```

A draft without goals has nothing to approve yet.

<a id="interface-isOwnedBy"></a>

**`isOwnedBy`** · `src/frontend/features/factory/panel/brainstormOverview.ts:99-100` · constant · ×2 files · ×2 uses

```ts
export const isOwnedBy
```

Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none.

<a id="interface-NEEDS_YOU_LOOK"></a>

**`NEEDS_YOU_LOOK`** · `src/frontend/features/factory/panel/brainstormOverview.ts:22` · constant · ×1 files · ×1 uses

```ts
export const NEEDS_YOU_LOOK: StateLook
```

An idea or plan that waits for the owner's answer or approval.

<a id="interface-OverviewSectionKey"></a>

**`OverviewSectionKey`** · `src/frontend/features/factory/panel/brainstormOverview.ts:18` · type · ×1 files · ×1 uses

```ts
export type OverviewSectionKey
```

<a id="interface-TaskLine"></a>

**`TaskLine`** · `src/frontend/features/factory/panel/brainstormOverview.ts:33` · interface · ×1 files · ×1 uses

```ts
export interface TaskLine
```

A fast-lane task an idea led to.

<a id="interface-brainstormOverview"></a>

**`brainstormOverview`** · `src/frontend/features/factory/panel/brainstormOverview.ts:364-468` · function · ×1 files · ×1 uses

```ts
export function brainstormOverview(brainstorm: Brainstorm): OverviewSection[]
```

The sections that have cards, in OVERVIEW_SECTIONS order; a section's cards by priority.

<a id="interface-OVERVIEW_SECTIONS"></a>

**`OVERVIEW_SECTIONS`** · `src/frontend/features/factory/panel/brainstormOverview.ts:17` · constant · ×0 files · ×0 uses

```ts
export const OVERVIEW_SECTIONS
```

<a id="interface-ParkAction"></a>

**`ParkAction`** · `src/frontend/features/factory/panel/brainstormOverview.ts:62` · type · ×0 files · ×0 uses

```ts
export type ParkAction
```

<a id="interface-PlanChain"></a>

**`PlanChain`** · `src/frontend/features/factory/panel/brainstormOverview.ts:45-51` · interface · ×0 files · ×0 uses

```ts
export interface PlanChain
```

What a plan comes from beside its ideas: each record once, in log order.
