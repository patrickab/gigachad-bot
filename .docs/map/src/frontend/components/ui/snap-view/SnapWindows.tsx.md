# `src/frontend/components/ui/snap-view/SnapWindows.tsx`

The floating views over the whole app; they do not block what lies behind them.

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
| [`SnapWindows`](#interface-SnapWindows) | function | ×1 | ×1 | Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDockInSidebar` also opens the… | `src/frontend/components/ui/snap-view/SnapWindows.tsx:206-248` |

<a id="interface-SnapWindows"></a>

**`SnapWindows`** · `src/frontend/components/ui/snap-view/SnapWindows.tsx:206-248` · function · ×1 files · ×1 uses

```tsx
export function SnapWindows({ activeTabId, onOpenAsTab, onDockInSidebar, onDocked }: { activeTabId: string | null; onOpenAsTab: (view: OpenView) => void; onDockInSidebar: (view: OpenView) => void; onDocked?: (view: OpenView) => void })
```

Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDockInSidebar` also opens the sidebar, `onDocked` hears of both.
