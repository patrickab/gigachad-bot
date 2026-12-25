# `src/frontend/components/ui/snap-view/detachDrag.ts`

Dragging a view out of its tab, side panel or sidebar: its card resists and springs back, an outline pops free, and the…

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/magnet.ts`](magnet.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/lib/pointer.ts`](../../../lib/pointer.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/FloatViewButton.tsx`](../../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../../features/pi/ThreadWidgets.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDetachDrag`](#interface-useDetachDrag) | function | ×4 | ×5 | The press handler of a handle that takes a view out of its place `from`; `onDetach` gets the window's place once it… | `src/frontend/components/ui/snap-view/detachDrag.ts:34-83` |
| [`detachOutline`](#interface-detachOutline) | constant | ×1 | ×1 | Where the view that popped free would open and the place it came from, null while none is free. | `src/frontend/components/ui/snap-view/detachDrag.ts:18` |

<a id="interface-useDetachDrag"></a>

**`useDetachDrag`** · `src/frontend/components/ui/snap-view/detachDrag.ts:34-83` · function · ×4 files · ×5 uses

```ts
export function useDetachDrag({ subject, id, from }: { subject: string; id?: string; from: DropTarget }, onDetach: (rect: SnapRect) => void): (event: ReactPointerEvent<HTMLElement>) => void
```

The press handler of a handle that takes a view out of its place `from`; `onDetach` gets the window's place once it popped free and is let go.

- `id` is the open view's, undefined for one that shows only in a tab of its own
- Unmounting or another `subject` (what the handle takes out was deleted or renamed elsewhere) ends the drag without detaching

<a id="interface-detachOutline"></a>

**`detachOutline`** · `src/frontend/components/ui/snap-view/detachDrag.ts:18` · constant · ×1 files · ×1 uses

```ts
export const detachOutline
```

Where the view that popped free would open and the place it came from, null while none is free.
