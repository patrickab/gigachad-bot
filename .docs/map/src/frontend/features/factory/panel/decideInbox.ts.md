# `src/frontend/features/factory/panel/decideInbox.ts`

Collects everything waiting for the owner's decision into one ordered inbox for the Factory sidebar

The owner's decisions arise in several places: structured questions asked by agents, open brainstorm questions and plans awaiting approval. This pure model gathers them once each, the most blocking kind first and the longest-waiting on top.

Consumes:
- The brainstorm overview's cards
- The backend's open structured asks, each with exactly one recommended option
- The nodes of the factory's work graph, to file items under them

Provides:
- The inbox items with a unique id, a title, their context and the time they have waited since
- The lettered options found in a question's text, and a short age label
- The same items by the plan, wave or task each belongs to, for the plan graph

Invariants:
- Coder questions, blocked or interrupted tasks and orchestrator questions to the supervisor are not collected; a structured ask is listed whoever asked it, also a wave or a task
- A question held by both an idea and its plan is one item naming both

Facts:
- Only questions of cards whose dot is `needsYou` count, so those of parked cards stay out
- A plan is not offered for approval when it has no specifications or is approved, started, cancelled or parked
- Lettered options are recognised only as `(a) … (b) …` in order from `a`, at least two and at most up to `h`
- An ask belongs to its task, else its wave; one that names only a session or a node outside the work graph is in the inbox alone
- A brainstorm question is filed under every plan that lists it as open

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../../lib/domain/decisions.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/decisionsByNodeId.ts`](decisionsByNodeId.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraph.tsx`](planGraph/PlanGraph.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecisionItem`](#interface-DecisionItem) | type | ×6 | ×14 |  | `src/frontend/features/factory/panel/decideInbox.ts:32-36` |
| [`ageLabel`](#interface-ageLabel) | function | ×2 | ×2 | How long an item waits: minutes under an hour, hours under a day, days under a week, then weeks. | `src/frontend/features/factory/panel/decideInbox.ts:128-136` |
| [`decisionItems`](#interface-decisionItems) | function | ×2 | ×3 | What needs the owner: most blocking kind first, oldest first within a kind. | `src/frontend/features/factory/panel/decideInbox.ts:82-86` |
| [`DecisionKind`](#interface-DecisionKind) | type | ×1 | ×2 |  | `src/frontend/features/factory/panel/decideInbox.ts:15` |
| [`answerOptions`](#interface-answerOptions) | function | ×1 | ×1 | The letters of an ask's listed options `(a) … (b) …`, in order from `a`; [] unless at least two follow each other. | `src/frontend/features/factory/panel/decideInbox.ts:115-123` |
| [`decisionsByNode`](#interface-decisionsByNode) | function | ×1 | ×1 | The items by the node of `work` each belongs to, in their order; an item without such a node is in the inbox alone. | `src/frontend/features/factory/panel/decideInbox.ts:89-112` |
| [`questionDecisionId`](#interface-questionDecisionId) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/decideInbox.ts:38` |
| [`recommendedIndex`](#interface-recommendedIndex) | constant | ×1 | ×1 | The index of the ask's recommended option; the contract guarantees exactly one. | `src/frontend/features/factory/panel/decideInbox.ts:72` |

<a id="interface-DecisionItem"></a>

**`DecisionItem`** · `src/frontend/features/factory/panel/decideInbox.ts:32-36` · type · ×6 files · ×14 uses

```ts
export type DecisionItem
```

<a id="interface-ageLabel"></a>

**`ageLabel`** · `src/frontend/features/factory/panel/decideInbox.ts:128-136` · function · ×2 files · ×2 uses

```ts
export function ageLabel(at: string, nowMs: number): string
```

How long an item waits: minutes under an hour, hours under a day, days under a week, then weeks.

<a id="interface-decisionItems"></a>

**`decisionItems`** · `src/frontend/features/factory/panel/decideInbox.ts:82-86` · function · ×2 files · ×3 uses

```ts
export function decisionItems(cards: readonly OverviewCard[], asks: readonly Ask[] = []): DecisionItem[]
```

What needs the owner: most blocking kind first, oldest first within a kind.

<a id="interface-DecisionKind"></a>

**`DecisionKind`** · `src/frontend/features/factory/panel/decideInbox.ts:15` · type · ×1 files · ×2 uses

```ts
export type DecisionKind
```

<a id="interface-answerOptions"></a>

**`answerOptions`** · `src/frontend/features/factory/panel/decideInbox.ts:115-123` · function · ×1 files · ×1 uses

```ts
export function answerOptions(text: string): string[]
```

The letters of an ask's listed options `(a) … (b) …`, in order from `a`; [] unless at least two follow each other.

<a id="interface-decisionsByNode"></a>

**`decisionsByNode`** · `src/frontend/features/factory/panel/decideInbox.ts:89-112` · function · ×1 files · ×1 uses

```ts
export function decisionsByNode(
  items: readonly DecisionItem[], cards: readonly OverviewCard[], work: WorkGraph,
): Map<string, DecisionItem[]>
```

The items by the node of `work` each belongs to, in their order; an item without such a node is in the inbox alone.

<a id="interface-questionDecisionId"></a>

**`questionDecisionId`** · `src/frontend/features/factory/panel/decideInbox.ts:38` · constant · ×1 files · ×1 uses

```ts
export const questionDecisionId
```

<a id="interface-recommendedIndex"></a>

**`recommendedIndex`** · `src/frontend/features/factory/panel/decideInbox.ts:72` · constant · ×1 files · ×1 uses

```ts
export const recommendedIndex
```

The index of the ask's recommended option; the contract guarantees exactly one.
