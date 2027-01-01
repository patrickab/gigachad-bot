# `src/frontend/features/factory/panel/brainstormDocument.ts`

Models the page of one brainstorm idea or plan: its headings and its merged question, decision and foreign-spec lists.

A card of the factory overview opens as a page of its own. This pure model derives that document from the overview's cards and says which headings the page and each specification of a plan show, and which specification is chosen (`tab`, the one shown unfolded).

Consumes:
- The sections and cards of the brainstorm overview model; nothing is read from the backend

Provides:
- The document of a card id, or null when no section holds it
- The headings of an idea's page, of a plan's own sections and of one specification, each in page order
- Whether a specification's text fields have been loaded, which decides whether they are shown

Invariants:
- Records are the overview's own objects and are never copied, so one record in two documents is the same log item
- Each question, decision and foreign specification appears once in its list of a plan document; a factory-made decision that answers one of the plan's own questions stands in the decision list and under that question
- A tab that is no specification of the plan, and any tab of an idea, resolves to the overview tab
- A section without content gets no heading; a specification's three text fields get theirs, empty or not, once they are loaded

Facts:
- Texts count as loaded when at least one of today, requirements and constraints is defined: a specification of an ended plan comes without all three until its plan is loaded
- A foreign specification is linked to its plan by plan name, so it has no link when no card carries that name

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BrainstormDocument`](#interface-BrainstormDocument) | type | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:18` |
| [`BuiltOnLine`](#interface-BuiltOnLine) | interface | ×1 | ×1 | A specification of another plan, the card `planId`; null when no card has its plan's name. | `src/frontend/features/factory/panel/brainstormDocument.ts:6` |
| [`DocumentHeading`](#interface-DocumentHeading) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:23` |
| [`DocumentSectionKey`](#interface-DocumentSectionKey) | type | ×1 | ×3 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:20-22` |
| [`IdeaDocument`](#interface-IdeaDocument) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:17` |
| [`PlanDocument`](#interface-PlanDocument) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:8-16` |
| [`documentHeadings`](#interface-documentHeadings) | constant | ×1 | ×1 | The headings in page order; a section without content gets none. | `src/frontend/features/factory/panel/brainstormDocument.ts:99-100` |
| [`documentOf`](#interface-documentOf) | function | ×1 | ×1 | The document of the card `documentId`; null when no section holds it. | `src/frontend/features/factory/panel/brainstormDocument.ts:52-59` |
| [`DocumentHeadings`](#interface-DocumentHeadings) | interface | ×0 | ×0 | `more` is what a reader seldom needs. | `src/frontend/features/factory/panel/brainstormDocument.ts:66` |

<a id="interface-BrainstormDocument"></a>

**`BrainstormDocument`** · `src/frontend/features/factory/panel/brainstormDocument.ts:18` · type · ×1 files · ×1 uses

```ts
export type BrainstormDocument
```

<a id="interface-BuiltOnLine"></a>

**`BuiltOnLine`** · `src/frontend/features/factory/panel/brainstormDocument.ts:6` · interface · ×1 files · ×1 uses

```ts
export interface BuiltOnLine
```

A specification of another plan, the card `planId`; null when no card has its plan's name.

<a id="interface-DocumentHeading"></a>

**`DocumentHeading`** · `src/frontend/features/factory/panel/brainstormDocument.ts:23` · interface · ×1 files · ×1 uses

```ts
export interface DocumentHeading
```

<a id="interface-DocumentSectionKey"></a>

**`DocumentSectionKey`** · `src/frontend/features/factory/panel/brainstormDocument.ts:20-22` · type · ×1 files · ×3 uses

```ts
export type DocumentSectionKey
```

<a id="interface-IdeaDocument"></a>

**`IdeaDocument`** · `src/frontend/features/factory/panel/brainstormDocument.ts:17` · interface · ×1 files · ×1 uses

```ts
export interface IdeaDocument
```

<a id="interface-PlanDocument"></a>

**`PlanDocument`** · `src/frontend/features/factory/panel/brainstormDocument.ts:8-16` · interface · ×1 files · ×1 uses

```ts
export interface PlanDocument
```

<a id="interface-documentHeadings"></a>

**`documentHeadings`** · `src/frontend/features/factory/panel/brainstormDocument.ts:99-100` · constant · ×1 files · ×1 uses

```ts
export const documentHeadings
```

The headings in page order; a section without content gets none.

<a id="interface-documentOf"></a>

**`documentOf`** · `src/frontend/features/factory/panel/brainstormDocument.ts:52-59` · function · ×1 files · ×1 uses

```ts
export function documentOf(sections: readonly OverviewSection[], documentId: string): BrainstormDocument | null
```

The document of the card `documentId`; null when no section holds it.

<a id="interface-DocumentHeadings"></a>

**`DocumentHeadings`** · `src/frontend/features/factory/panel/brainstormDocument.ts:66` · interface · ×0 files · ×0 uses

```ts
export interface DocumentHeadings
```

`more` is what a reader seldom needs.
