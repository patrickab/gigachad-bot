# `src/frontend/features/pi/decideInbox.ts`

The Factory sidebar's Decide inbox model: every item that waits on the owner, each once. Pure, no React;…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/DecideInbox.tsx`](DecideInbox.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecisionItem`](#interface-DecisionItem) | type | ×1 | ×3 |  | `src/frontend/features/pi/decideInbox.ts:30-34` |
| [`DecisionKind`](#interface-DecisionKind) | type | ×1 | ×2 |  | `src/frontend/features/pi/decideInbox.ts:13` |
| [`SessionWave`](#interface-SessionWave) | type | ×1 | ×2 | The session's waves as the inbox reads them. | `src/frontend/features/pi/decideInbox.ts:37` |
| [`ageLabel`](#interface-ageLabel) | function | ×1 | ×1 | How long an item waits: minutes under an hour, hours under a day, days under a week, then weeks. | `src/frontend/features/pi/decideInbox.ts:124-132` |
| [`answerOptions`](#interface-answerOptions) | function | ×1 | ×1 | The letters of an ask's listed options `(a) … (b) …`, in order from `a`; [] unless at least two follow each other. | `src/frontend/features/pi/decideInbox.ts:111-119` |
| [`decisionItems`](#interface-decisionItems) | function | ×1 | ×1 | What waits on the owner: most blocking kind first, oldest first within a kind. | `src/frontend/features/pi/decideInbox.ts:104-108` |
| [`questionDecisionId`](#interface-questionDecisionId) | constant | ×1 | ×1 |  | `src/frontend/features/pi/decideInbox.ts:42` |
| [`taskDecisionId`](#interface-taskDecisionId) | constant | ×1 | ×1 |  | `src/frontend/features/pi/decideInbox.ts:43` |
| [`firstLine`](#interface-firstLine) | function | ×0 | ×0 | The first non-blank line of `text` without its markdown heading or list marker. | `src/frontend/features/pi/decideInbox.ts:47-50` |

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

<a id="interface-SessionWave"></a>

**`SessionWave`** · `src/frontend/features/pi/decideInbox.ts:37` · type · ×1 files · ×2 uses

```ts
export type SessionWave
```

The session's waves as the inbox reads them.

<a id="interface-ageLabel"></a>

**`ageLabel`** · `src/frontend/features/pi/decideInbox.ts:124-132` · function · ×1 files · ×1 uses

```ts
export function ageLabel(at: string, nowMs: number): string
```

How long an item waits: minutes under an hour, hours under a day, days under a week, then weeks.

<a id="interface-answerOptions"></a>

**`answerOptions`** · `src/frontend/features/pi/decideInbox.ts:111-119` · function · ×1 files · ×1 uses

```ts
export function answerOptions(text: string): string[]
```

The letters of an ask's listed options `(a) … (b) …`, in order from `a`; [] unless at least two follow each other.

<a id="interface-decisionItems"></a>

**`decisionItems`** · `src/frontend/features/pi/decideInbox.ts:104-108` · function · ×1 files · ×1 uses

```ts
export function decisionItems(cards: readonly OverviewCard[], tasks: readonly FactoryListedTask[], waves: readonly SessionWave[]): DecisionItem[]
```

What waits on the owner: most blocking kind first, oldest first within a kind.

<a id="interface-questionDecisionId"></a>

**`questionDecisionId`** · `src/frontend/features/pi/decideInbox.ts:42` · constant · ×1 files · ×1 uses

```ts
export const questionDecisionId
```

<a id="interface-taskDecisionId"></a>

**`taskDecisionId`** · `src/frontend/features/pi/decideInbox.ts:43` · constant · ×1 files · ×1 uses

```ts
export const taskDecisionId
```

<a id="interface-firstLine"></a>

**`firstLine`** · `src/frontend/features/pi/decideInbox.ts:47-50` · function · ×0 files · ×0 uses

```ts
export function firstLine(text: string): string
```

The first non-blank line of `text` without its markdown heading or list marker.
