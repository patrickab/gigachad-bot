# `src/frontend/features/factory/panel/brainstormDocument.ts`

Builds the readable page of one brainstorm idea or plan: its tabs, headings and merged question and decision lists

The Factory sidebar's Plans tab shows the list of cards, the plan graph or one card opened as a document. This pure model derives that document from the overview's cards: a plan gets an overview tab and one tab per specification, an idea a single page.

Consumes:
- The sections and cards of the brainstorm overview model; nothing is read from the backend

Provides:
- The document of a card id, or null when no section holds it
- The headings of a tab in page order, which also serve as the outline's jump targets

Invariants:
- Records are the overview's own objects and are never copied, so one record in two documents is the same log item
- Each question, decision and foreign specification appears once in its list of a plan document; a factory-made decision that answers one of the plan's own questions stands in the decision list and under that question
- An unknown tab resolves to the overview tab
- A section without content gets no heading, except a specification's three text fields, which always do

Facts:
- A foreign specification is linked to its plan by plan name, so it has no link when no card carries that name

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](FactorySidebar.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](../../pi/factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/factory/factoryPaths.ts`](../../pi/factory/factoryPaths.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../pi/factory/snapFactoryView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OVERVIEW_TAB`](#interface-OVERVIEW_TAB) | constant | ×7 | ×13 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:10` |
| [`DocumentTarget`](#interface-DocumentTarget) | interface | ×6 | ×9 | What the panel shows instead of the list: the document of card `documentId` on tab `tab`. | `src/frontend/features/factory/panel/brainstormDocument.ts:14-19` |
| [`DocumentTab`](#interface-DocumentTab) | type | ×5 | ×10 | OVERVIEW_TAB or a specification's record id. | `src/frontend/features/factory/panel/brainstormDocument.ts:12` |
| [`DocumentView`](#interface-DocumentView) | type | ×4 | ×6 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:20` |
| [`BrainstormDocument`](#interface-BrainstormDocument) | type | ×1 | ×2 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:36` |
| [`BuiltOnLine`](#interface-BuiltOnLine) | interface | ×1 | ×1 | A specification of another plan in this plan's chain; planId: the card id of the plan with its plan_name, null when… | `src/frontend/features/factory/panel/brainstormDocument.ts:23` |
| [`DocumentSectionKey`](#interface-DocumentSectionKey) | type | ×1 | ×3 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:38-40` |
| [`IdeaDocument`](#interface-IdeaDocument) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:35` |
| [`PlanDocument`](#interface-PlanDocument) | interface | ×1 | ×2 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:25-34` |
| [`documentHeadings`](#interface-documentHeadings) | function | ×1 | ×1 | The headings of `resolvedTab(document, tab)`; a section without content gets none, except a specification's three text… | `src/frontend/features/factory/panel/brainstormDocument.ts:127-131` |
| [`documentOf`](#interface-documentOf) | function | ×1 | ×1 | The document of the card with id `documentId` in any section; null when no section holds it. | `src/frontend/features/factory/panel/brainstormDocument.ts:73-80` |
| [`resolvedTab`](#interface-resolvedTab) | function | ×1 | ×1 | `tab` when the document has it (a plan's OVERVIEW_TAB or one of its specification ids), else OVERVIEW_TAB. An idea has… | `src/frontend/features/factory/panel/brainstormDocument.ts:83-87` |
| [`DocumentHeading`](#interface-DocumentHeading) | interface | ×0 | ×0 | One heading of a tab, in page order: `key` names the section and the outline's jump target, `title` its text. | `src/frontend/features/factory/panel/brainstormDocument.ts:42` |

<a id="interface-OVERVIEW_TAB"></a>

**`OVERVIEW_TAB`** · `src/frontend/features/factory/panel/brainstormDocument.ts:10` · constant · ×7 files · ×13 uses

```ts
export const OVERVIEW_TAB
```

<a id="interface-DocumentTarget"></a>

**`DocumentTarget`** · `src/frontend/features/factory/panel/brainstormDocument.ts:14-19` · interface · ×6 files · ×9 uses

```ts
export interface DocumentTarget
```

What the panel shows instead of the list: the document of card `documentId` on tab `tab`.

<a id="interface-DocumentTab"></a>

**`DocumentTab`** · `src/frontend/features/factory/panel/brainstormDocument.ts:12` · type · ×5 files · ×10 uses

```ts
export type DocumentTab
```

OVERVIEW_TAB or a specification's record id.

<a id="interface-DocumentView"></a>

**`DocumentView`** · `src/frontend/features/factory/panel/brainstormDocument.ts:20` · type · ×4 files · ×6 uses

```ts
export type DocumentView
```

<a id="interface-BrainstormDocument"></a>

**`BrainstormDocument`** · `src/frontend/features/factory/panel/brainstormDocument.ts:36` · type · ×1 files · ×2 uses

```ts
export type BrainstormDocument
```

<a id="interface-BuiltOnLine"></a>

**`BuiltOnLine`** · `src/frontend/features/factory/panel/brainstormDocument.ts:23` · interface · ×1 files · ×1 uses

```ts
export interface BuiltOnLine
```

A specification of another plan in this plan's chain; planId: the card id of the plan with its plan_name, null when none.

<a id="interface-DocumentSectionKey"></a>

**`DocumentSectionKey`** · `src/frontend/features/factory/panel/brainstormDocument.ts:38-40` · type · ×1 files · ×3 uses

```ts
export type DocumentSectionKey
```

<a id="interface-IdeaDocument"></a>

**`IdeaDocument`** · `src/frontend/features/factory/panel/brainstormDocument.ts:35` · interface · ×1 files · ×1 uses

```ts
export interface IdeaDocument
```

<a id="interface-PlanDocument"></a>

**`PlanDocument`** · `src/frontend/features/factory/panel/brainstormDocument.ts:25-34` · interface · ×1 files · ×2 uses

```ts
export interface PlanDocument
```

<a id="interface-documentHeadings"></a>

**`documentHeadings`** · `src/frontend/features/factory/panel/brainstormDocument.ts:127-131` · function · ×1 files · ×1 uses

```ts
export function documentHeadings(document: BrainstormDocument, tab: DocumentTab): DocumentHeading[]
```

The headings of `resolvedTab(document, tab)`; a section without content gets none, except a specification's three text fields.

<a id="interface-documentOf"></a>

**`documentOf`** · `src/frontend/features/factory/panel/brainstormDocument.ts:73-80` · function · ×1 files · ×1 uses

```ts
export function documentOf(sections: readonly OverviewSection[], documentId: string): BrainstormDocument | null
```

The document of the card with id `documentId` in any section; null when no section holds it.

<a id="interface-resolvedTab"></a>

**`resolvedTab`** · `src/frontend/features/factory/panel/brainstormDocument.ts:83-87` · function · ×1 files · ×1 uses

```ts
export function resolvedTab(document: BrainstormDocument, tab: DocumentTab): DocumentTab
```

`tab` when the document has it (a plan's OVERVIEW_TAB or one of its specification ids), else OVERVIEW_TAB. An idea has only OVERVIEW_TAB.

<a id="interface-DocumentHeading"></a>

**`DocumentHeading`** · `src/frontend/features/factory/panel/brainstormDocument.ts:42` · interface · ×0 files · ×0 uses

```ts
export interface DocumentHeading
```

One heading of a tab, in page order: `key` names the section and the outline's jump target, `title` its text.
