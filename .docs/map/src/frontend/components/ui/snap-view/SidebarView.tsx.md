# `src/frontend/components/ui/snap-view/SidebarView.tsx`

Shows the view docked in the left sidebar, under its bar, and lets it be dragged out again.

Consumes:
- The open views, their kinds and the detach drag

Provides:
- The docked view, or null, and its sidebar rendering with a float button and close

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/app/_components/AppSidebar.tsx`](../../../app/_components/AppSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SidebarView`](#interface-SidebarView) | function | ×1 | ×1 | `view` filling the left sidebar under its bar. `onCollapse` shuts the sidebar, whose own button it hides. | `src/frontend/components/ui/snap-view/SidebarView.tsx:17-29` |
| [`useSidebarView`](#interface-useSidebarView) | function | ×1 | ×1 | The view docked in the left sidebar, null without one. | `src/frontend/components/ui/snap-view/SidebarView.tsx:12-14` |

<a id="interface-SidebarView"></a>

**`SidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:17-29` · function · ×1 files · ×1 uses

```tsx
export function SidebarView({ view, onCollapse }: { view: OpenView; onCollapse: () => void })
```

`view` filling the left sidebar under its bar. `onCollapse` shuts the sidebar, whose own button it hides.

<a id="interface-useSidebarView"></a>

**`useSidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:12-14` · function · ×1 files · ×1 uses

```tsx
export function useSidebarView(): OpenView | null
```

The view docked in the left sidebar, null without one.
