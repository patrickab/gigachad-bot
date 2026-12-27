# `src/frontend/features/pi/factoryCard.ts`

Reads and checks the event cards the agent factory attaches to its notices, and derives what their view needs

The factory sends each event (a wave, task, review finding, decision or landed plan) with a ready-made card, a structured summary meant for people. This file validates that untrusted structure and extracts from it the contract changes, open-point counts and orchestrator questions the card view shows separately.

Consumes:
- `details.card` of a factory notice or `factory` tool result, card contract version 1

Provides:
- A typed card, or null when there is none of version 1, its kind is not listed in `CARD_KINDS` or it has no title
- A card's rows split into contract changes and remaining rows
- The wave whose orchestrator a card asks to be answered
- The keys of all notices in a transcript that carry a card

Invariants:
- Unknown fields are dropped and malformed entries skipped; one bad entry never loses the card
- Rows whose counts are shown as points are removed from the row list, so no count shows twice

Facts:
- `summary` is a Markdown text on a merged wave's card and a list of sections on a plan's: readers tell them apart by type
- A card kind the factory sends but `CARD_KINDS` lacks is refused whole
- The card's `cost` is in cents, a specification's `cost` in dollars
- Several meanings are read from row labels and texts (`next` with `waves.message`, `open points`, `minors`): a wording change in the factory silently disables them
- A change's `old` and `new` rows must directly follow its change row
- The file name differs from the view `FactoryCard.tsx` only in case

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](FactoryCard.tsx.md)
- [`src/frontend/features/pi/FactoryNotices.tsx`](FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/factoryView.tsx`](factoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryCard`](#interface-factoryCard) | function | ×4 | ×4 | The card in `details.card`, or null when there is none of version 1. | `src/frontend/features/pi/factoryCard.ts:121-149` |
| [`FactoryCard`](#interface-FactoryCard) | interface | ×2 | ×4 |  | `src/frontend/features/pi/factoryCard.ts:30-60` |
| [`FactoryCardChange`](#interface-FactoryCardChange) | interface | ×1 | ×1 | One changed part of a contract: `place` is the row's text (`&lt;path>` or `&lt;path> · &lt;section>`), shown as it is. | `src/frontend/features/pi/factoryCard.ts:169` |
| [`FactoryCardFinding`](#interface-FactoryCardFinding) | interface | ×1 | ×2 |  | `src/frontend/features/pi/factoryCard.ts:13` |
| [`FactoryCardPoints`](#interface-FactoryCardPoints) | interface | ×1 | ×1 | The counts a card carries in its rows `minors` and `open points`; null = the card does not say. | `src/frontend/features/pi/factoryCard.ts:195` |
| [`FactoryCardRow`](#interface-FactoryCardRow) | interface | ×1 | ×2 |  | `src/frontend/features/pi/factoryCard.ts:12` |
| [`FactoryCardSection`](#interface-FactoryCardSection) | interface | ×1 | ×1 | A section of a plan summary; items are one line of inline markdown each. | `src/frontend/features/pi/factoryCard.ts:28` |
| [`FactoryCardSpecification`](#interface-FactoryCardSpecification) | interface | ×1 | ×2 |  | `src/frontend/features/pi/factoryCard.ts:18-26` |
| [`FactoryCardTask`](#interface-FactoryCardTask) | interface | ×1 | ×1 | A task of a wave; `commit` absent when it landed none. | `src/frontend/features/pi/factoryCard.ts:17` |
| [`FindingSeverity`](#interface-FindingSeverity) | type | ×1 | ×2 |  | `src/frontend/features/pi/factoryCard.ts:10` |
| [`SEVERITIES`](#interface-SEVERITIES) | constant | ×1 | ×1 |  | `src/frontend/features/pi/factoryCard.ts:7` |
| [`cardBody`](#interface-cardBody) | function | ×1 | ×1 | The contract changes of `card` (a change row, then its `old` and `new` rows) and its remaining rows. | `src/frontend/features/pi/factoryCard.ts:174-192` |
| [`cardPoints`](#interface-cardPoints) | function | ×1 | ×1 | The card's points, or null when it has no row `open points` whose text starts with a count. | `src/frontend/features/pi/factoryCard.ts:206-217` |
| [`factoryRulings`](#interface-factoryRulings) | function | ×1 | ×1 | The rulings of `messages` (a Pi transcript's). | `src/frontend/features/pi/factoryCard.ts:236-245` |
| [`orchestratorQuestionWave`](#interface-orchestratorQuestionWave) | function | ×1 | ×1 | The wave id (prefix) an orchestrator-question card asks for, null for any other card. | `src/frontend/features/pi/factoryCard.ts:152-155` |
| [`splitConventionalTitle`](#interface-splitConventionalTitle) | function | ×1 | ×1 | A title split into its conventional `type(scope)` prefix (null when it is no conventional title) and its text. | `src/frontend/features/pi/factoryCard.ts:161-164` |
| [`CARD_KINDS`](#interface-CARD_KINDS) | constant | ×0 | ×0 |  | `src/frontend/features/pi/factoryCard.ts:6` |
| [`CHANGE_KINDS`](#interface-CHANGE_KINDS) | constant | ×0 | ×0 |  | `src/frontend/features/pi/factoryCard.ts:166` |
| [`FactoryCardBody`](#interface-FactoryCardBody) | interface | ×0 | ×0 | A card's rows split into the contract changes and the rows that are none, both in the card's order. | `src/frontend/features/pi/factoryCard.ts:171` |
| [`FactoryCardChangeKind`](#interface-FactoryCardChangeKind) | type | ×0 | ×0 |  | `src/frontend/features/pi/factoryCard.ts:167` |
| [`FactoryCardCommit`](#interface-FactoryCardCommit) | interface | ×0 | ×0 | A landed commit: its short sha and subject line. | `src/frontend/features/pi/factoryCard.ts:15` |
| [`FactoryCardKind`](#interface-FactoryCardKind) | type | ×0 | ×0 |  | `src/frontend/features/pi/factoryCard.ts:9` |
| [`FactoryRulings`](#interface-FactoryRulings) | interface | ×0 | ×0 | What a transcript's factory events say about rulings: the keys of its notices with a card. | `src/frontend/features/pi/factoryCard.ts:229-231` |

<a id="interface-factoryCard"></a>

**`factoryCard`** · `src/frontend/features/pi/factoryCard.ts:121-149` · function · ×4 files · ×4 uses

```ts
export function factoryCard(details: unknown): FactoryCard | null
```

The card in `details.card`, or null when there is none of version 1.

<a id="interface-FactoryCard"></a>

**`FactoryCard`** · `src/frontend/features/pi/factoryCard.ts:30-60` · interface · ×2 files · ×4 uses

```ts
export interface FactoryCard
```

<a id="interface-FactoryCardChange"></a>

**`FactoryCardChange`** · `src/frontend/features/pi/factoryCard.ts:169` · interface · ×1 files · ×1 uses

```ts
export interface FactoryCardChange
```

One changed part of a contract: `place` is the row's text (`<path>` or `<path> · <section>`), shown as it is.

<a id="interface-FactoryCardFinding"></a>

**`FactoryCardFinding`** · `src/frontend/features/pi/factoryCard.ts:13` · interface · ×1 files · ×2 uses

```ts
export interface FactoryCardFinding
```

<a id="interface-FactoryCardPoints"></a>

**`FactoryCardPoints`** · `src/frontend/features/pi/factoryCard.ts:195` · interface · ×1 files · ×1 uses

```ts
export interface FactoryCardPoints
```

The counts a card carries in its rows `minors` and `open points`; null = the card does not say.

<a id="interface-FactoryCardRow"></a>

**`FactoryCardRow`** · `src/frontend/features/pi/factoryCard.ts:12` · interface · ×1 files · ×2 uses

```ts
export interface FactoryCardRow
```

<a id="interface-FactoryCardSection"></a>

**`FactoryCardSection`** · `src/frontend/features/pi/factoryCard.ts:28` · interface · ×1 files · ×1 uses

```ts
export interface FactoryCardSection
```

A section of a plan summary; items are one line of inline markdown each.

<a id="interface-FactoryCardSpecification"></a>

**`FactoryCardSpecification`** · `src/frontend/features/pi/factoryCard.ts:18-26` · interface · ×1 files · ×2 uses

```ts
export interface FactoryCardSpecification
```

<a id="interface-FactoryCardTask"></a>

**`FactoryCardTask`** · `src/frontend/features/pi/factoryCard.ts:17` · interface · ×1 files · ×1 uses

```ts
export interface FactoryCardTask
```

A task of a wave; `commit` absent when it landed none.

<a id="interface-FindingSeverity"></a>

**`FindingSeverity`** · `src/frontend/features/pi/factoryCard.ts:10` · type · ×1 files · ×2 uses

```ts
export type FindingSeverity
```

<a id="interface-SEVERITIES"></a>

**`SEVERITIES`** · `src/frontend/features/pi/factoryCard.ts:7` · constant · ×1 files · ×1 uses

```ts
export const SEVERITIES
```

<a id="interface-cardBody"></a>

**`cardBody`** · `src/frontend/features/pi/factoryCard.ts:174-192` · function · ×1 files · ×1 uses

```ts
export function cardBody(card: FactoryCard): FactoryCardBody
```

The contract changes of `card` (a change row, then its `old` and `new` rows) and its remaining rows.

<a id="interface-cardPoints"></a>

**`cardPoints`** · `src/frontend/features/pi/factoryCard.ts:206-217` · function · ×1 files · ×1 uses

```ts
export function cardPoints(card: FactoryCard): FactoryCardPoints | null
```

The card's points, or null when it has no row `open points` whose text starts with a count.

<a id="interface-factoryRulings"></a>

**`factoryRulings`** · `src/frontend/features/pi/factoryCard.ts:236-245` · function · ×1 files · ×1 uses

```ts
export function factoryRulings(messages: readonly EventLike[]): FactoryRulings
```

The rulings of `messages` (a Pi transcript's).

<a id="interface-orchestratorQuestionWave"></a>

**`orchestratorQuestionWave`** · `src/frontend/features/pi/factoryCard.ts:152-155` · function · ×1 files · ×1 uses

```ts
export function orchestratorQuestionWave(card: FactoryCard): string | null
```

The wave id (prefix) an orchestrator-question card asks for, null for any other card.

<a id="interface-splitConventionalTitle"></a>

**`splitConventionalTitle`** · `src/frontend/features/pi/factoryCard.ts:161-164` · function · ×1 files · ×1 uses

```ts
export function splitConventionalTitle(title: string): { prefix: string | null; text: string }
```

A title split into its conventional `type(scope)` prefix (null when it is no conventional title) and its text.

<a id="interface-CARD_KINDS"></a>

**`CARD_KINDS`** · `src/frontend/features/pi/factoryCard.ts:6` · constant · ×0 files · ×0 uses

```ts
export const CARD_KINDS
```

<a id="interface-CHANGE_KINDS"></a>

**`CHANGE_KINDS`** · `src/frontend/features/pi/factoryCard.ts:166` · constant · ×0 files · ×0 uses

```ts
export const CHANGE_KINDS
```

<a id="interface-FactoryCardBody"></a>

**`FactoryCardBody`** · `src/frontend/features/pi/factoryCard.ts:171` · interface · ×0 files · ×0 uses

```ts
export interface FactoryCardBody
```

A card's rows split into the contract changes and the rows that are none, both in the card's order.

<a id="interface-FactoryCardChangeKind"></a>

**`FactoryCardChangeKind`** · `src/frontend/features/pi/factoryCard.ts:167` · type · ×0 files · ×0 uses

```ts
export type FactoryCardChangeKind
```

<a id="interface-FactoryCardCommit"></a>

**`FactoryCardCommit`** · `src/frontend/features/pi/factoryCard.ts:15` · interface · ×0 files · ×0 uses

```ts
export interface FactoryCardCommit
```

A landed commit: its short sha and subject line.

<a id="interface-FactoryCardKind"></a>

**`FactoryCardKind`** · `src/frontend/features/pi/factoryCard.ts:9` · type · ×0 files · ×0 uses

```ts
export type FactoryCardKind
```

<a id="interface-FactoryRulings"></a>

**`FactoryRulings`** · `src/frontend/features/pi/factoryCard.ts:229-231` · interface · ×0 files · ×0 uses

```ts
export interface FactoryRulings
```

What a transcript's factory events say about rulings: the keys of its notices with a card.
