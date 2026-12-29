# `src/frontend/components/content/passages/CommentTray.tsx`

Bar of the comments waiting to be sent to one recipient, with their list and a Send button.

Consumes:
- The comment store

Provides:
- Listing, deleting and sending of waiting comments
- A window event asking the surface that shows a comment to bring it into view

Facts:
- Without `onSend` it sits above a composer, whose next message takes the comments along

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imports

- [`src/frontend/components/content/passages/commentStore.ts`](commentStore.ts.md)
- [`src/frontend/components/content/passages/passage.ts`](passage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/passages/Passages.tsx`](Passages.tsx.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/latex/LatexComments.tsx`](../../../features/latex/LatexComments.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CommentTray`](#interface-CommentTray) | function | ×4 | ×4 |  | `src/frontend/components/content/passages/CommentTray.tsx:15-53` |
| [`REVEAL_COMMENT`](#interface-REVEAL_COMMENT) | constant | ×1 | ×1 | Window event that asks the surface showing a comment to bring it into view, the comment's id as its detail. | `src/frontend/components/content/passages/CommentTray.tsx:11` |

<a id="interface-CommentTray"></a>

**`CommentTray`** · `src/frontend/components/content/passages/CommentTray.tsx:15-53` · function · ×4 files · ×4 uses

```tsx
export function CommentTray({ recipient, onSend, isSending = false, className }: {
  recipient: string
  /** Absent above a composer, whose next message takes them along. */
  onSend?: () => void
  isSending?: boolean
  className?: string
})
```

<a id="interface-REVEAL_COMMENT"></a>

**`REVEAL_COMMENT`** · `src/frontend/components/content/passages/CommentTray.tsx:11` · constant · ×1 files · ×1 uses

```tsx
export const REVEAL_COMMENT
```

Window event that asks the surface showing a comment to bring it into view, the comment's id as its detail.
