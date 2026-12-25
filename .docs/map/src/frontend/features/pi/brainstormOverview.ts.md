# `src/frontend/features/pi/brainstormOverview.ts`

Turns a repository's brainstorm records into the idea and plan cards of the Plans tab, sorted into status sections

A brainstorm is a set of append-only logs (ideas, questions, decisions, plans, specifications and more) linked by a graph that also holds the factory's waves, tasks and agents. This pure model indexes that graph once, walks it from each record and yields every idea and plan as one card under Needs you, Building, Ideas, Landed or Parked. The decision inbox, the document pages and the fast-lane cards build on its cards.

Consumes:
- The narrowed brainstorm answer: the record logs, the factory's graph, whose `from` links point upward to a node's parents, and the optional `work` graph for a plan's park action
- The plan tree model, which fills the tree of every plan card

Provides:
- The non-empty sections in fixed order, each with its sorted cards
- For every question, the ideas it belongs to, from which an answer's decision is recorded
- For every plan, the chain of ideas, questions, decisions and foreign specifications it came from
- For every plan, whether it is parked and which of Park or Unpark the factory offers

Invariants:
- A card or record line needs both its log item and a graph node of the same kind; otherwise it is skipped, never thrown on
- This model gives the status dot `needsYou` only to cards of the section Needs you and to references to them; a fast-lane card can carry it under Building
- A cancelled or parked plan stands under Parked, whatever waits on it
- A chain record is filed once, under its nearest chain idea; records reaching no idea form a last group without one

Facts:
- A question counts as answered only when a decision names it directly in `from`
- A plan that is neither cancelled nor parked stays in Needs you until it is approved and also started in the factory
- A plan's park action is null when `work` is absent or its node names neither Park nor Unpark
- Records of authors other than `user` and `supervisor` count as factory-made, which decides where a decision is shown
- Specifications belong to a plan by `plan_name`, not by a graph link
- The upward walk for a card stops at the first idea or plan; the chain walk goes on through ideas
- Older items can lack fields: no factory plans, priority 0 and an empty title are assumed

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/planTree.ts`](planTree.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/pi/decideInbox.ts`](decideInbox.ts.md)
- [`src/frontend/features/pi/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/pi/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OverviewCard`](#interface-OverviewCard) | type | ×4 | ×14 |  | `src/frontend/features/pi/brainstormOverview.ts:124` |
| [`QuestionLine`](#interface-QuestionLine) | interface | ×4 | ×8 | answers: the decisions whose `from` names the question directly; empty = open question. ideaIds: ids of the idea… | `src/frontend/features/pi/brainstormOverview.ts:39` |
| [`AgentEntry`](#interface-AgentEntry) | interface | ×3 | ×5 | An agent node as its row shows it (contract agent-window); `handle` opens its window. tier null also for a tier the… | `src/frontend/features/pi/brainstormOverview.ts:43-45` |
| [`PlanCard`](#interface-PlanCard) | interface | ×3 | ×7 |  | `src/frontend/features/pi/brainstormOverview.ts:95-123` |
| [`IdeaCard`](#interface-IdeaCard) | interface | ×2 | ×4 |  | `src/frontend/features/pi/brainstormOverview.ts:86-94` |
| [`OverviewDot`](#interface-OverviewDot) | type | ×2 | ×8 | done green, notYet grey, working blue, landing yellow (in review or merging), blocked danger; needsYou bright ink, set… | `src/frontend/features/pi/brainstormOverview.ts:33` |
| [`OverviewSection`](#interface-OverviewSection) | interface | ×2 | ×3 | title: "Needs you" \| "Building" \| "Ideas" \| "Landed" \| "Parked"; isOpenAtFirst false for landed and parked only. | `src/frontend/features/pi/brainstormOverview.ts:30` |
| [`SpecificationLine`](#interface-SpecificationLine) | interface | ×2 | ×4 | repo: directory name (last path segment) of `specification.repo`, or of the brainstorm's repo when empty stage: one… | `src/frontend/features/pi/brainstormOverview.ts:56-59` |
| [`CardReference`](#interface-CardReference) | interface | ×1 | ×1 | A card another card refers to (idea &lt;-> plan); `id` is the referred card's id. | `src/frontend/features/pi/brainstormOverview.ts:41` |
| [`OVERVIEW_SECTIONS`](#interface-OVERVIEW_SECTIONS) | constant | ×1 | ×1 |  | `src/frontend/features/pi/brainstormOverview.ts:27` |
| [`OverviewSectionKey`](#interface-OverviewSectionKey) | type | ×1 | ×4 |  | `src/frontend/features/pi/brainstormOverview.ts:28` |
| [`TaskLine`](#interface-TaskLine) | interface | ×1 | ×1 | A fast-lane task an idea led to, or a task of a specification's wave; agents: its own, graph order. | `src/frontend/features/pi/brainstormOverview.ts:47` |
| [`WaveLine`](#interface-WaveLine) | interface | ×1 | ×1 | A wave of a specification: its stage and its tasks, graph order. | `src/frontend/features/pi/brainstormOverview.ts:49` |
| [`agentEntry`](#interface-agentEntry) | function | ×1 | ×1 | An agent node as its row's entry; none for a node without its agent's data. | `src/frontend/features/pi/brainstormOverview.ts:357-361` |
| [`brainstormOverview`](#interface-brainstormOverview) | function | ×1 | ×1 | The Brainstorm tab's sections, non-empty ones only, in OVERVIEW_SECTIONS order; ideas before plans on equal priority. | `src/frontend/features/pi/brainstormOverview.ts:484-589` |
| [`emptySection`](#interface-emptySection) | constant | ×1 | ×1 | The section `key` without cards, for a list that adds cards of its own to it. | `src/frontend/features/pi/brainstormOverview.ts:132-133` |
| [`ChainGroup`](#interface-ChainGroup) | interface | ×0 | ×0 | One idea of a plan's chain with the chain records filed under it; idea null for the records reaching no chain idea.… | `src/frontend/features/pi/brainstormOverview.ts:65-70` |
| [`ParkAction`](#interface-ParkAction) | type | ×0 | ×0 |  | `src/frontend/features/pi/brainstormOverview.ts:84` |

<a id="interface-OverviewCard"></a>

**`OverviewCard`** · `src/frontend/features/pi/brainstormOverview.ts:124` · type · ×4 files · ×14 uses

```ts
export type OverviewCard
```

<a id="interface-QuestionLine"></a>

**`QuestionLine`** · `src/frontend/features/pi/brainstormOverview.ts:39` · interface · ×4 files · ×8 uses

```ts
export interface QuestionLine
```

answers: the decisions whose `from` names the question directly; empty = open question.
ideaIds: ids of the idea records in the question's reach, log order; what an answer's decision comes from beside the question.

<a id="interface-AgentEntry"></a>

**`AgentEntry`** · `src/frontend/features/pi/brainstormOverview.ts:43-45` · interface · ×3 files · ×5 uses

```ts
export interface AgentEntry
```

An agent node as its row shows it (contract agent-window); `handle` opens its window. tier null also for a tier the frontend does not know.

<a id="interface-PlanCard"></a>

**`PlanCard`** · `src/frontend/features/pi/brainstormOverview.ts:95-123` · interface · ×3 files · ×7 uses

```ts
export interface PlanCard extends CardBase
```

<a id="interface-IdeaCard"></a>

**`IdeaCard`** · `src/frontend/features/pi/brainstormOverview.ts:86-94` · interface · ×2 files · ×4 uses

```ts
export interface IdeaCard extends CardBase
```

<a id="interface-OverviewDot"></a>

**`OverviewDot`** · `src/frontend/features/pi/brainstormOverview.ts:33` · type · ×2 files · ×8 uses

```ts
export type OverviewDot
```

done green, notYet grey, working blue, landing yellow (in review or merging), blocked danger; needsYou bright ink, set only on cards of the needsYou section.

<a id="interface-OverviewSection"></a>

**`OverviewSection`** · `src/frontend/features/pi/brainstormOverview.ts:30` · interface · ×2 files · ×3 uses

```ts
export interface OverviewSection
```

title: "Needs you" | "Building" | "Ideas" | "Landed" | "Parked"; isOpenAtFirst false for landed and parked only.

<a id="interface-SpecificationLine"></a>

**`SpecificationLine`** · `src/frontend/features/pi/brainstormOverview.ts:56-59` · interface · ×2 files · ×4 uses

```ts
export interface SpecificationLine
```

repo: directory name (last path segment) of `specification.repo`, or of the brainstorm's repo when empty
stage: one word for its waves' stage, "" when none applies
detailStore: the plan store whose `plans.get` shows this specification's work; null while the plan has not started
waves: the specification's wave nodes, graph order; [] when none

<a id="interface-CardReference"></a>

**`CardReference`** · `src/frontend/features/pi/brainstormOverview.ts:41` · interface · ×1 files · ×1 uses

```ts
export interface CardReference
```

A card another card refers to (idea <-> plan); `id` is the referred card's id.

<a id="interface-OVERVIEW_SECTIONS"></a>

**`OVERVIEW_SECTIONS`** · `src/frontend/features/pi/brainstormOverview.ts:27` · constant · ×1 files · ×1 uses

```ts
export const OVERVIEW_SECTIONS
```

<a id="interface-OverviewSectionKey"></a>

**`OverviewSectionKey`** · `src/frontend/features/pi/brainstormOverview.ts:28` · type · ×1 files · ×4 uses

```ts
export type OverviewSectionKey
```

<a id="interface-TaskLine"></a>

**`TaskLine`** · `src/frontend/features/pi/brainstormOverview.ts:47` · interface · ×1 files · ×1 uses

```ts
export interface TaskLine
```

A fast-lane task an idea led to, or a task of a specification's wave; agents: its own, graph order.

<a id="interface-WaveLine"></a>

**`WaveLine`** · `src/frontend/features/pi/brainstormOverview.ts:49` · interface · ×1 files · ×1 uses

```ts
export interface WaveLine
```

A wave of a specification: its stage and its tasks, graph order.

<a id="interface-agentEntry"></a>

**`agentEntry`** · `src/frontend/features/pi/brainstormOverview.ts:357-361` · function · ×1 files · ×1 uses

```ts
export function agentEntry(node: BrainstormGraphNode): AgentEntry[]
```

An agent node as its row's entry; none for a node without its agent's data.

<a id="interface-brainstormOverview"></a>

**`brainstormOverview`** · `src/frontend/features/pi/brainstormOverview.ts:484-589` · function · ×1 files · ×1 uses

```ts
export function brainstormOverview(brainstorm: Brainstorm): OverviewSection[]
```

The Brainstorm tab's sections, non-empty ones only, in OVERVIEW_SECTIONS order; ideas before plans on equal priority.

<a id="interface-emptySection"></a>

**`emptySection`** · `src/frontend/features/pi/brainstormOverview.ts:132-133` · constant · ×1 files · ×1 uses

```ts
export const emptySection
```

The section `key` without cards, for a list that adds cards of its own to it.

<a id="interface-ChainGroup"></a>

**`ChainGroup`** · `src/frontend/features/pi/brainstormOverview.ts:65-70` · interface · ×0 files · ×0 uses

```ts
export interface ChainGroup
```

One idea of a plan's chain with the chain records filed under it; idea null for the records reaching no chain idea.
specifications: chain specifications of another plan (the plan's own are its lines).

<a id="interface-ParkAction"></a>

**`ParkAction`** · `src/frontend/features/pi/brainstormOverview.ts:84` · type · ×0 files · ×0 uses

```ts
export type ParkAction
```
