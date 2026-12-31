# `src/frontend/features/factory/panel/brainstormDocument.ts`

Builds the readable page of one brainstorm idea or plan: its tabs, headings and merged question and decision lists

A card of the factory overview opens as a page beside the tab. This pure model derives that document from the overview's cards: a plan gets an overview tab and one tab per specification, an idea a single page.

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
- The overview tab of a plan lists its specifications under a heading, beside the tab per specification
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
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../../pi/session-page/Orchestrators.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../../pi/session-page/SessionOverview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OVERVIEW_TAB`](#interface-OVERVIEW_TAB) | constant | ×10 | ×16 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:5` |
| [`DocumentTarget`](#interface-DocumentTarget) | interface | ×8 | ×12 | `documentId` is the id of a card, or of a wave or task, which has no document. | `src/frontend/features/factory/panel/brainstormDocument.ts:9-14` |
| [`DocumentTab`](#interface-DocumentTab) | type | ×5 | ×10 | OVERVIEW_TAB or a specification's record id. | `src/frontend/features/factory/panel/brainstormDocument.ts:7` |
| [`DocumentView`](#interface-DocumentView) | type | ×4 | ×6 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:15` |
| [`BrainstormDocument`](#interface-BrainstormDocument) | type | ×1 | ×2 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:30` |
| [`BuiltOnLine`](#interface-BuiltOnLine) | interface | ×1 | ×1 | A specification of another plan, the card `planId`; null when no card has its plan's name. | `src/frontend/features/factory/panel/brainstormDocument.ts:18` |
| [`DocumentHeading`](#interface-DocumentHeading) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:35` |
| [`DocumentSectionKey`](#interface-DocumentSectionKey) | type | ×1 | ×4 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:32-34` |
| [`IdeaDocument`](#interface-IdeaDocument) | interface | ×1 | ×1 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:29` |
| [`PlanDocument`](#interface-PlanDocument) | interface | ×1 | ×2 |  | `src/frontend/features/factory/panel/brainstormDocument.ts:20-28` |
| [`documentHeadings`](#interface-documentHeadings) | constant | ×1 | ×1 | The headings in page order; a section without content gets none. | `src/frontend/features/factory/panel/brainstormDocument.ts:117-118` |
| [`documentOf`](#interface-documentOf) | function | ×1 | ×1 | The document of the card `documentId`; null when no section holds it. | `src/frontend/features/factory/panel/brainstormDocument.ts:64-71` |
| [`resolvedTab`](#interface-resolvedTab) | function | ×1 | ×1 | `tab` when the document has it, else OVERVIEW_TAB. | `src/frontend/features/factory/panel/brainstormDocument.ts:74-78` |
| [`specificationHeadings`](#interface-specificationHeadings) | function | ×1 | ×1 | Its work once there is some, its three text fields always. | `src/frontend/features/factory/panel/brainstormDocument.ts:97-104` |

<a id="interface-OVERVIEW_TAB"></a>

**`OVERVIEW_TAB`** · `src/frontend/features/factory/panel/brainstormDocument.ts:5` · constant · ×10 files · ×16 uses

```ts
export const OVERVIEW_TAB
```

<a id="interface-DocumentTarget"></a>

**`DocumentTarget`** · `src/frontend/features/factory/panel/brainstormDocument.ts:9-14` · interface · ×8 files · ×12 uses

```ts
export interface DocumentTarget
```

`documentId` is the id of a card, or of a wave or task, which has no document.

<a id="interface-DocumentTab"></a>

**`DocumentTab`** · `src/frontend/features/factory/panel/brainstormDocument.ts:7` · type · ×5 files · ×10 uses

```ts
export type DocumentTab
```

OVERVIEW_TAB or a specification's record id.

<a id="interface-DocumentView"></a>

**`DocumentView`** · `src/frontend/features/factory/panel/brainstormDocument.ts:15` · type · ×4 files · ×6 uses

```ts
export type DocumentView
```

<a id="interface-BrainstormDocument"></a>

**`BrainstormDocument`** · `src/frontend/features/factory/panel/brainstormDocument.ts:30` · type · ×1 files · ×2 uses

```ts
export type BrainstormDocument
```

<a id="interface-BuiltOnLine"></a>

**`BuiltOnLine`** · `src/frontend/features/factory/panel/brainstormDocument.ts:18` · interface · ×1 files · ×1 uses

```ts
export interface BuiltOnLine
```

A specification of another plan, the card `planId`; null when no card has its plan's name.

<a id="interface-DocumentHeading"></a>

**`DocumentHeading`** · `src/frontend/features/factory/panel/brainstormDocument.ts:35` · interface · ×1 files · ×1 uses

```ts
export interface DocumentHeading
```

<a id="interface-DocumentSectionKey"></a>

**`DocumentSectionKey`** · `src/frontend/features/factory/panel/brainstormDocument.ts:32-34` · type · ×1 files · ×4 uses

```ts
export type DocumentSectionKey
```

<a id="interface-IdeaDocument"></a>

**`IdeaDocument`** · `src/frontend/features/factory/panel/brainstormDocument.ts:29` · interface · ×1 files · ×1 uses

```ts
export interface IdeaDocument
```

<a id="interface-PlanDocument"></a>

**`PlanDocument`** · `src/frontend/features/factory/panel/brainstormDocument.ts:20-28` · interface · ×1 files · ×2 uses

```ts
export interface PlanDocument
```

<a id="interface-documentHeadings"></a>

**`documentHeadings`** · `src/frontend/features/factory/panel/brainstormDocument.ts:117-118` · constant · ×1 files · ×1 uses

```ts
export const documentHeadings
```

The headings in page order; a section without content gets none.

<a id="interface-documentOf"></a>

**`documentOf`** · `src/frontend/features/factory/panel/brainstormDocument.ts:64-71` · function · ×1 files · ×1 uses

```ts
export function documentOf(sections: readonly OverviewSection[], documentId: string): BrainstormDocument | null
```

The document of the card `documentId`; null when no section holds it.

<a id="interface-resolvedTab"></a>

**`resolvedTab`** · `src/frontend/features/factory/panel/brainstormDocument.ts:74-78` · function · ×1 files · ×1 uses

```ts
export function resolvedTab(document: BrainstormDocument, tab: DocumentTab): DocumentTab
```

`tab` when the document has it, else OVERVIEW_TAB.

<a id="interface-specificationHeadings"></a>

**`specificationHeadings`** · `src/frontend/features/factory/panel/brainstormDocument.ts:97-104` · function · ×1 files · ×1 uses

```ts
export function specificationHeadings(line: SpecificationLine): DocumentHeading[]
```

Its work once there is some, its three text fields always.
