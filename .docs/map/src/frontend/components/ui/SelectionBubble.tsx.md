# `src/frontend/components/ui/SelectionBubble.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/features/editor/diff/BranchDiff.tsx`](../../features/editor/diff/BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SelectionBubble`](#interface-SelectionBubble) | function | ×3 | ×3 | Speech bubble button whose tip touches the lower-left corner of a text selection's `bounds`. Pressing it keeps the… | `src/frontend/components/ui/SelectionBubble.tsx:6-28` |

<a id="interface-SelectionBubble"></a>

**`SelectionBubble`** · `src/frontend/components/ui/SelectionBubble.tsx:6-28` · function · ×3 files · ×3 uses

```tsx
export function SelectionBubble({ bounds, label, onActivate }: { bounds: DOMRect; label: string; onActivate: () => void })
```

Speech bubble button whose tip touches the lower-left corner of a text selection's `bounds`. Pressing it keeps the selection.
