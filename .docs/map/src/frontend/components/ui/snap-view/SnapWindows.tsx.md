# `src/frontend/components/ui/snap-view/SnapWindows.tsx`

Draws the floating view windows and handles their dragging, resizing and snapping into docks.

Consumes:
- The open views store, the snap geometry and the shared pointer capture
- A view popped out of a dock, whose drag it carries on

Provides:
- Windows that dock as a tab, in the side panel or in the sidebar when dropped on an edge

Facts:
- Starting a drag first ends one still running, e.g. when a second finger takes over
- Windows are drawn in a fixed order and stacked by level, since moving a window's element would end its drag and focus

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](../FloatingWindow.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/frame.ts`](frame.ts.md)
- [`src/frontend/components/ui/snap-view/magnet.ts`](magnet.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/pointer.ts`](../../../lib/pointer.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SnapWindows`](#interface-SnapWindows) | function | ×1 | ×1 | Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDockInSidebar` also opens the… | `src/frontend/components/ui/snap-view/SnapWindows.tsx:207-249` |

<a id="interface-SnapWindows"></a>

**`SnapWindows`** · `src/frontend/components/ui/snap-view/SnapWindows.tsx:207-249` · function · ×1 files · ×1 uses

```tsx
export function SnapWindows({ activeTabId, onOpenAsTab, onDockInSidebar, onDocked }: { activeTabId: string | null; onOpenAsTab: (view: OpenView) => void; onDockInSidebar: (view: OpenView) => void; onDocked?: (view: OpenView) => void })
```

Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDockInSidebar` also opens the sidebar, `onDocked` hears of both.
