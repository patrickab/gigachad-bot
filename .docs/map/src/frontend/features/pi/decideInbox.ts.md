# `src/frontend/features/pi/decideInbox.ts`

The Factory sidebar's Decide inbox model: every item that needs the owner, each once. Pure, no React; DecideInbox.tsx…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/lib/domain/decisions.ts`](../../lib/domain/decisions.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/pi/DecidedForYou.tsx`](DecidedForYou.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ageLabel`](#interface-ageLabel) | function | ×2 | ×2 | How long an item waits: minutes under an hour, hours under a day, days under a week, then weeks. | `src/frontend/features/pi/decideInbox.ts:100-108` |
| [`DecisionItem`](#interface-DecisionItem) | type | ×1 | ×3 |  | `src/frontend/features/pi/decideInbox.ts:30-34` |
| [`DecisionKind`](#interface-DecisionKind) | type | ×1 | ×2 |  | `src/frontend/features/pi/decideInbox.ts:13` |
| [`answerOptions`](#interface-answerOptions) | function | ×1 | ×1 | The letters of an ask's listed options `(a) … (b) …`, in order from `a`; [] unless at least two follow each other. | `src/frontend/features/pi/decideInbox.ts:87-95` |
| [`decisionItems`](#interface-decisionItems) | function | ×1 | ×1 | What needs the owner: most blocking kind first, oldest first within a kind. | `src/frontend/features/pi/decideInbox.ts:80-84` |
| [`questionDecisionId`](#interface-questionDecisionId) | constant | ×1 | ×1 |  | `src/frontend/features/pi/decideInbox.ts:36` |
| [`recommendedIndex`](#interface-recommendedIndex) | constant | ×1 | ×1 | The index of the ask's recommended option; the contract guarantees exactly one. | `src/frontend/features/pi/decideInbox.ts:70` |

<a id="interface-ageLabel"></a>

**`ageLabel`** · `src/frontend/features/pi/decideInbox.ts:100-108` · function · ×2 files · ×2 uses

```ts
export function ageLabel(at: string, nowMs: number): string
```

How long an item waits: minutes under an hour, hours under a day, days under a week, then weeks.

<a id="interface-DecisionItem"></a>

**`DecisionItem`** · `src/frontend/features/pi/decideInbox.ts:30-34` · type · ×1 files · ×3 uses

```ts
export type DecisionItem
```

<a id="interface-DecisionKind"></a>

**`DecisionKind`** · `src/frontend/features/pi/decideInbox.ts:13` · type · ×1 files · ×2 uses

```ts
export type DecisionKind
```

<a id="interface-answerOptions"></a>

**`answerOptions`** · `src/frontend/features/pi/decideInbox.ts:87-95` · function · ×1 files · ×1 uses

```ts
export function answerOptions(text: string): string[]
```

The letters of an ask's listed options `(a) … (b) …`, in order from `a`; [] unless at least two follow each other.

<a id="interface-decisionItems"></a>

**`decisionItems`** · `src/frontend/features/pi/decideInbox.ts:80-84` · function · ×1 files · ×1 uses

```ts
export function decisionItems(cards: readonly OverviewCard[], asks: readonly Ask[] = []): DecisionItem[]
```

What needs the owner: most blocking kind first, oldest first within a kind.

<a id="interface-questionDecisionId"></a>

**`questionDecisionId`** · `src/frontend/features/pi/decideInbox.ts:36` · constant · ×1 files · ×1 uses

```ts
export const questionDecisionId
```

<a id="interface-recommendedIndex"></a>

**`recommendedIndex`** · `src/frontend/features/pi/decideInbox.ts:70` · constant · ×1 files · ×1 uses

```ts
export const recommendedIndex
```

The index of the ask's recommended option; the contract guarantees exactly one.
