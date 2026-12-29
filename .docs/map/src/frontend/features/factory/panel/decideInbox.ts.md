# `src/frontend/features/factory/panel/decideInbox.ts`

Collects the open brainstorm questions and unapproved plans that wait on the owner into one ordered list

This display-free model gathers each once, questions before plan approvals and the longest-waiting first within a kind, and files them under the plan graph's nodes.

Consumes:
- The brainstorm overview's cards
- The nodes of the factory's work graph, to file items under them

Provides:
- The decision items with a unique id, title, context, waiting-since time and Markdown text
- The same items by plan graph node
- The lettered options found in a question's text

Invariants:
- A task that waits for an answer or is blocked belongs to the supervisor and is never listed
- A question held by several cards is one item naming them all, ideas first

Facts:
- Only questions of cards whose dot is `needsYou` count
- A plan is offered for approval only with specifications and while not approved, started, cancelled or parked
- Lettered options are recognised only as `(a) … (b) …` in order from `a`, at least two and at most up to `h`
- A question is filed under every plan that lists it as open; an item without a node in the work graph is left out of the map by node

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/decisionsByNodeId.ts`](decisionsByNodeId.ts.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphDetails.tsx`](planGraph/PlanGraphDetails.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/features/factory/panel/usePlanPages.ts`](usePlanPages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecisionItem`](#interface-DecisionItem) | type | ×5 | ×12 |  | `src/frontend/features/factory/panel/decideInbox.ts:22-25` |
| [`decisionItems`](#interface-decisionItems) | function | ×2 | ×2 | What needs the owner: most blocking kind first, oldest first within a kind. | `src/frontend/features/factory/panel/decideInbox.ts:60-64` |
| [`DecisionKind`](#interface-DecisionKind) | type | ×1 | ×2 |  | `src/frontend/features/factory/panel/decideInbox.ts:6` |
| [`answerOptions`](#interface-answerOptions) | function | ×1 | ×1 | The letters of the options a question lists as `(a) … (b) …`, in order from `a`; [] for fewer than two. | `src/frontend/features/factory/panel/decideInbox.ts:92-100` |
| [`decisionsByNode`](#interface-decisionsByNode) | function | ×1 | ×1 | The items by the nodes of `work` they belong to; one without such a node is left out. | `src/frontend/features/factory/panel/decideInbox.ts:67-89` |
| [`questionDecisionId`](#interface-questionDecisionId) | constant | ×1 | ×1 |  | `src/frontend/features/factory/panel/decideInbox.ts:27` |

<a id="interface-DecisionItem"></a>

**`DecisionItem`** · `src/frontend/features/factory/panel/decideInbox.ts:22-25` · type · ×5 files · ×12 uses

```ts
export type DecisionItem
```

<a id="interface-decisionItems"></a>

**`decisionItems`** · `src/frontend/features/factory/panel/decideInbox.ts:60-64` · function · ×2 files · ×2 uses

```ts
export function decisionItems(cards: readonly OverviewCard[]): DecisionItem[]
```

What needs the owner: most blocking kind first, oldest first within a kind.

<a id="interface-DecisionKind"></a>

**`DecisionKind`** · `src/frontend/features/factory/panel/decideInbox.ts:6` · type · ×1 files · ×2 uses

```ts
export type DecisionKind
```

<a id="interface-answerOptions"></a>

**`answerOptions`** · `src/frontend/features/factory/panel/decideInbox.ts:92-100` · function · ×1 files · ×1 uses

```ts
export function answerOptions(text: string): string[]
```

The letters of the options a question lists as `(a) … (b) …`, in order from `a`; [] for fewer than two.

<a id="interface-decisionsByNode"></a>

**`decisionsByNode`** · `src/frontend/features/factory/panel/decideInbox.ts:67-89` · function · ×1 files · ×1 uses

```ts
export function decisionsByNode(
  items: readonly DecisionItem[], cards: readonly OverviewCard[], work: WorkGraph,
): Map<string, DecisionItem[]>
```

The items by the nodes of `work` they belong to; one without such a node is left out.

<a id="interface-questionDecisionId"></a>

**`questionDecisionId`** · `src/frontend/features/factory/panel/decideInbox.ts:27` · constant · ×1 files · ×1 uses

```ts
export const questionDecisionId
```
