# `src/frontend/components/content/passages/PassageActions.tsx`

The Ask and Comment buttons shown next to selected text.

Consumes:
- The selection's screen rectangle

Provides:
- A floating toolbar in the page body with whichever of the two actions is given

Facts:
- The buttons prevent the pointer-down default so that pressing one keeps the selection

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imported by

- [`src/frontend/components/content/passages/Passages.tsx`](Passages.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../../features/editor/diff/DiffSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PassageActions`](#interface-PassageActions) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/PassageActions.tsx:20-34` |

<a id="interface-PassageActions"></a>

**`PassageActions`** · `src/frontend/components/content/passages/PassageActions.tsx:20-34` · function · ×2 files · ×2 uses

```tsx
export function PassageActions({ bounds, onAsk, onComment }: { bounds: DOMRect; onAsk?: () => void; onComment?: () => void })
```
