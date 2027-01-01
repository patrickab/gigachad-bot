# `src/frontend/app/_components/CanvasLedge.tsx`

The ledge of a canvas that fills the center: it takes the canvas into the left sidebar, and what it was opened over…

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/components/ui/snap-view/Ledge.tsx`](../../components/ui/snap-view/Ledge.tsx.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../features/editor/snapViews.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasLedge`](#interface-CanvasLedge) | function | ×1 | ×1 |  | `src/frontend/app/_components/CanvasLedge.tsx:23-31` |
| [`useLeaveItem`](#interface-useLeaveItem) | function | ×1 | ×1 | Let go of what the tab shows: a tab opened for it closes and its docked views float, any other shows its chat. | `src/frontend/app/_components/CanvasLedge.tsx:13-21` |

<a id="interface-CanvasLedge"></a>

**`CanvasLedge`** · `src/frontend/app/_components/CanvasLedge.tsx:23-31` · function · ×1 files · ×1 uses

```tsx
export function CanvasLedge({ path, projectSlug }: { path: string; projectSlug: string | null })
```

<a id="interface-useLeaveItem"></a>

**`useLeaveItem`** · `src/frontend/app/_components/CanvasLedge.tsx:13-21` · function · ×1 files · ×1 uses

```tsx
export function useLeaveItem(): () => void
```

Let go of what the tab shows: a tab opened for it closes and its docked views float, any other shows its chat.
