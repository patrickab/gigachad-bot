# `src/frontend/components/ui/snap-view/Ledge.tsx`

The grip on the top edge of a view that lives in two places, large in the center or in the left sidebar: dragged…

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/detachDrag.ts`](detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/frame.ts`](frame.ts.md)
- [`src/frontend/components/ui/snap-view/magnet.ts`](magnet.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/lib/pointer.ts`](../../../lib/pointer.ts.md)

## Imported by

- [`src/frontend/app/_components/CanvasLedge.tsx`](../../../app/_components/CanvasLedge.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Ledge`](#interface-Ledge) | function | ×2 | ×2 | Its host is positioned and as wide as the view. | `src/frontend/components/ui/snap-view/Ledge.tsx:26-71` |

<a id="interface-Ledge"></a>

**`Ledge`** · `src/frontend/components/ui/snap-view/Ledge.tsx:26-71` · function · ×2 files · ×2 uses

```tsx
export function Ledge({ place, noun, onMove }: LedgeProps)
```

Its host is positioned and as wide as the view.
