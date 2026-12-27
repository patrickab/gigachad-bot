# `src/frontend/components/content/passages/Passages.tsx`

Lets a user ask about or comment on text selected in rendered content, on any surface.

A surface names its content root, who receives the comments and how to read a selection; this component adds the buttons, cards and highlights.

Consumes:
- The comment store, passage anchoring and highlight marks
- The selection hook and the tab's activity

Provides:
- Ask and Comment at a selection, notes reopened by pressing their highlight
- Comments whose lines and changed state are kept up to date while the document is shown

Facts:
- With `isPartial` or without a `documentKey`, comments are not re-anchored to what the root shows
- Highlights are no elements, so presses on them are found by their place

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imports

- [`src/frontend/components/content/passages/CommentTray.tsx`](CommentTray.tsx.md)
- [`src/frontend/components/content/passages/PassageActions.tsx`](PassageActions.tsx.md)
- [`src/frontend/components/content/passages/PassageCards.tsx`](PassageCards.tsx.md)
- [`src/frontend/components/content/passages/commentStore.ts`](commentStore.ts.md)
- [`src/frontend/components/content/passages/passage.ts`](passage.ts.md)
- [`src/frontend/components/content/passages/shownText.ts`](shownText.ts.md)
- [`src/frontend/components/content/passages/usePassageMarks.ts`](usePassageMarks.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useSelectionAction.ts`](../../../hooks/useSelectionAction.ts.md)

## Imported by

- [`src/frontend/components/content/pdf/pdfPassages.ts`](../pdf/pdfPassages.ts.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/conversation/answerPassage.ts`](../../../features/conversation/answerPassage.ts.md)
- [`src/frontend/features/editor/diff/BranchDiff.tsx`](../../../features/editor/diff/BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../../features/factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/latex/LatexComments.tsx`](../../../features/latex/LatexComments.tsx.md)
- [`src/frontend/features/pi/ThreadAsk.tsx`](../../../features/pi/ThreadAsk.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/Workbench.tsx`](../../../features/workbench/Workbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AskProps`](#interface-AskProps) | interface | ×6 | ×7 | What an ask surface draws at the passage, `AskCard` with its own way to an answer. | `src/frontend/components/content/passages/Passages.tsx:34` |
| [`Passages`](#interface-Passages) | function | ×6 | ×6 |  | `src/frontend/components/content/passages/Passages.tsx:68-183` |
| [`ReadPassage`](#interface-ReadPassage) | interface | ×3 | ×3 | What a surface knows about a selected range. | `src/frontend/components/content/passages/Passages.tsx:23-29` |
| [`SelectedPassage`](#interface-SelectedPassage) | interface | ×2 | ×3 |  | `src/frontend/components/content/passages/Passages.tsx:31` |
| [`PassageScopes`](usePassageMarks.ts.md#interface-PassageScopes) | re-export | ×1 | ×1 | from src/frontend/components/content/passages/usePassageMarks.ts | `src/frontend/components/content/passages/Passages.tsx:20` |

<a id="interface-AskProps"></a>

**`AskProps`** · `src/frontend/components/content/passages/Passages.tsx:34` · interface · ×6 files · ×7 uses

```tsx
export interface AskProps
```

What an ask surface draws at the passage, `AskCard` with its own way to an answer.

<a id="interface-Passages"></a>

**`Passages`** · `src/frontend/components/content/passages/Passages.tsx:68-183` · function · ×6 files · ×6 uses

```tsx
export function Passages({ root, recipient, read, documentKey, isPartial = false, scopes, onAdded, linesAt, canComment = true, isShown = true, renderAsk, onPoint }: PassagesProps)
```

<a id="interface-ReadPassage"></a>

**`ReadPassage`** · `src/frontend/components/content/passages/Passages.tsx:23-29` · interface · ×3 files · ×3 uses

```tsx
export interface ReadPassage
```

What a surface knows about a selected range.

<a id="interface-SelectedPassage"></a>

**`SelectedPassage`** · `src/frontend/components/content/passages/Passages.tsx:31` · interface · ×2 files · ×3 uses

```tsx
export interface SelectedPassage extends ReadPassage
```

<a id="interface-PassageScopes"></a>

**`PassageScopes`** · `src/frontend/components/content/passages/Passages.tsx:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/components/content/passages/usePassageMarks.ts`](usePassageMarks.ts.md#interface-PassageScopes)
