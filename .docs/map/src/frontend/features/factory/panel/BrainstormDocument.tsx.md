# `src/frontend/features/factory/panel/BrainstormDocument.tsx`

Full page for one brainstorm idea or plan, with its texts, questions, specifications and work

Cards in the overview stay short; this page holds the depth: texts, questions with their answers, decisions, points, feedback and the work done. A plan has an overview tab and one tab per specification, and an outline jumps to the sections of the open tab.

Consumes:
- The document model, which decides the sections of a tab, their order and headings, and which tab is valid
- The record pieces of the brainstorm cards for every editable part
- The open tab, held by the caller
- The caller's actions with the loaded brainstorm in them: it tells which texts are still to come, and loads an ended plan

Provides:
- The document view with its header, outline, tabs and sections
- Edits and refusals reported against the document's card through the caller's actions
- Showing an ended plan that is not loaded loads it

Invariants:
- A section shows only when the model lists a heading for it; content prepared for an unlisted section is never drawn
- The tab panel is keyed by the shown tab: without it an editor left open by a refused save would save its text into the next specification
- Points and feedback are read only

Facts:
- Switching tabs discards an editor still open in the tab panel, with its unsaved text
- The document prop shadows the browser's global document, so DOM access needs globalThis.document
- A new section needs both a heading in the model and a content entry here

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/content/passages/passageText.ts`](../../../components/content/passages/passageText.ts.md)
- [`src/frontend/components/content/passages/shownText.ts`](../../../components/content/passages/shownText.ts.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/UnloadedPlan.tsx`](UnloadedPlan.tsx.md)
- [`src/frontend/features/factory/panel/brainstormDocument.ts`](brainstormDocument.ts.md)
- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](FactoryItemPage.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](../../pi/factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../../pi/session-page/Orchestrators.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanDiscussion`](#interface-PlanDiscussion) | interface | ×2 | ×3 | The chat a document is discussed with. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:29-33` |
| [`BrainstormDocument`](#interface-BrainstormDocument) | function | ×1 | ×1 | The document of an idea or plan; `actions` and `refusal` belong to its card, `tab` is the specification that is… | `src/frontend/features/factory/panel/BrainstormDocument.tsx:245-296` |
| [`SpecificationDetails`](#interface-SpecificationDetails) | function | ×1 | ×1 | What a specification asks for and the work on it, its texts edited in place. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:181-193` |

<a id="interface-PlanDiscussion"></a>

**`PlanDiscussion`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:29-33` · interface · ×2 files · ×3 uses

```tsx
export interface PlanDiscussion
```

The chat a document is discussed with.

<a id="interface-BrainstormDocument"></a>

**`BrainstormDocument`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:245-296` · function · ×1 files · ×1 uses

```tsx
export function BrainstormDocument({ document, tab, onSelectTab, refusal, onDismissRefusal, actions, belowHeader, discussion, isShown }: {
  document: BrainstormDocumentModel
  tab: DocumentTab
  onSelectTab: (tab: DocumentTab) => void
  refusal: string | null
  onDismissRefusal: () => void
  actions: OverviewActions
  /** What is known of the record beside its texts. */
  belowHeader: ReactNode
  discussion: PlanDiscussion | null
  /** Whether the panel is in sight: the cards at its passages hide with it. */
  isShown: boolean
})
```

The document of an idea or plan; `actions` and `refusal` belong to its card, `tab` is the specification that is unfolded.

<a id="interface-SpecificationDetails"></a>

**`SpecificationDetails`** · `src/frontend/features/factory/panel/BrainstormDocument.tsx:181-193` · function · ×1 files · ×1 uses

```tsx
export function SpecificationDetails({ line, actions }: { line: SpecificationLine; actions: OverviewActions })
```

What a specification asks for and the work on it, its texts edited in place.
