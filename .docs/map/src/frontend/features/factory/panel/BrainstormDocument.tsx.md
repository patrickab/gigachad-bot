# `src/frontend/features/factory/panel/BrainstormDocument.tsx`

Full page for one brainstorm idea or plan, with its texts, questions, specifications and work

Cards in the overview stay short; this page holds the depth: texts edited in place, questions with their answers, decisions, points, feedback and the work done. A plan's specifications stand as fold-out rows, one open at a time, and an outline jumps to the sections below them.

Consumes:
- The document model, which decides the sections, their order and headings, which specification is unfolded and whether its texts are there
- The record pieces of the brainstorm cards for every editable part
- The unfolded specification (`tab`), held by the caller
- The caller's actions with the loaded brainstorm in them, through which an ended plan is loaded

Provides:
- The document view with its header, specifications, outline and sections
- Edits and refusals reported against the document's card through the caller's actions
- Showing an ended plan that is not loaded loads it
- Where the caller passes a chat, selected text of the page or of an unfolded specification can be asked about or commented on, naming the record to the chat's agent

Invariants:
- A section shows only when the model lists a heading for it; content prepared for an unlisted section is never drawn
- Points and feedback are read only

Facts:
- A folded specification's content is unmounted, so an editor open in it ends when it folds
- A specification another plan builds on shows its texts here only when no card has its plan's name and its texts are loaded
- The outline shows only with more than one heading and lists no specification's sections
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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanDiscussion`](#interface-PlanDiscussion) | interface | ×2 | ×3 | The chat a document is discussed with. | `src/frontend/features/factory/panel/BrainstormDocument.tsx:29-33` |
| [`BrainstormDocument`](#interface-BrainstormDocument) | function | ×1 | ×1 | The document of an idea or plan; `actions` and `refusal` belong to its card, `tab` is the specification that is… | `src/frontend/features/factory/panel/BrainstormDocument.tsx:245-296` |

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
