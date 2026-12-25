# `src/frontend/components/ui/SelectionBubble.tsx`

Speech-bubble button that appears at a text selection, to act on the selected text.

Consumes:
- The selection's bounds in viewport coordinates

Provides:
- Pressing it keeps the text selected, because the press's default is prevented

Facts:
- Fixed in the page body and never re-measured: the owner must update or remove it when the page scrolls
- The offsets match the tip drawn in its SVG: change both together

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/components/content/PassageComments.tsx`](../content/PassageComments.tsx.md)
- [`src/frontend/features/editor/diff/BranchDiff.tsx`](../../features/editor/diff/BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SelectionBubble`](#interface-SelectionBubble) | function | ×4 | ×4 | Speech bubble button whose tip touches the lower-left corner of a text selection's `bounds`. Pressing it keeps the… | `src/frontend/components/ui/SelectionBubble.tsx:6-28` |

<a id="interface-SelectionBubble"></a>

**`SelectionBubble`** · `src/frontend/components/ui/SelectionBubble.tsx:6-28` · function · ×4 files · ×4 uses

```tsx
export function SelectionBubble({ bounds, label, onActivate }: { bounds: DOMRect; label: string; onActivate: () => void })
```

Speech bubble button whose tip touches the lower-left corner of a text selection's `bounds`. Pressing it keeps the selection.
