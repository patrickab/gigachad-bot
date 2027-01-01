# `src/frontend/components/ui/snap-view/SidebarView.tsx`

The left sidebar's head with tool buttons, and the view docked in the sidebar in place of the navigation.

Consumes:
- The open views, their kinds, the mode operations and the detach drag

Provides:
- The docked view, or null
- A head with buttons for the app-wide tools and the open mode's tool, a float button and the collapse button
- The docked view's rendering; a view that is no tool gets its own bar

Facts:
- The list of a docked tool is marked with `data-mode-navigator`, which the arrow keys of the modes walk
- Dragging the head takes a docked tool out into a window

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/CoverCenterButton.tsx`](../CoverCenterButton.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../IconButton.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/snap-view/Ledge.tsx`](Ledge.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](sidebarTools.ts.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/app/_components/AppSidebar.tsx`](../../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](ModeKeys.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../../features/navigation/SidebarContext.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSidebarView`](#interface-useSidebarView) | function | ×2 | ×2 | The view docked in the left sidebar, null without one. | `src/frontend/components/ui/snap-view/SidebarView.tsx:22-24` |
| [`NAVIGATOR_ATTRIBUTE`](#interface-NAVIGATOR_ATTRIBUTE) | constant | ×1 | ×2 | Marks the list of the open mode, which the arrow keys walk. | `src/frontend/components/ui/snap-view/SidebarView.tsx:19` |
| [`SidebarHead`](#interface-SidebarHead) | function | ×1 | ×1 | The sidebar's top row. Dragging it takes a docked tool out. | `src/frontend/components/ui/snap-view/SidebarView.tsx:27-49` |
| [`SidebarView`](#interface-SidebarView) | function | ×1 | ×1 | `view` filling the left sidebar: one with a ledge has just that, any other that is no tool a bar with a button for… | `src/frontend/components/ui/snap-view/SidebarView.tsx:52-82` |

<a id="interface-useSidebarView"></a>

**`useSidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:22-24` · function · ×2 files · ×2 uses

```tsx
export function useSidebarView(): OpenView | null
```

The view docked in the left sidebar, null without one.

<a id="interface-NAVIGATOR_ATTRIBUTE"></a>

**`NAVIGATOR_ATTRIBUTE`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:19` · constant · ×1 files · ×2 uses

```tsx
export const NAVIGATOR_ATTRIBUTE
```

Marks the list of the open mode, which the arrow keys walk.

<a id="interface-SidebarHead"></a>

**`SidebarHead`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:27-49` · function · ×1 files · ×1 uses

```tsx
export function SidebarHead({ hasTools, onCollapse }: { hasTools: boolean; onCollapse: () => void })
```

The sidebar's top row. Dragging it takes a docked tool out.

<a id="interface-SidebarView"></a>

**`SidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:52-82` · function · ×1 files · ×1 uses

```tsx
export function SidebarView({ view, onCollapse }: { view: OpenView; onCollapse: () => void })
```

`view` filling the left sidebar: one with a ledge has just that, any other that is no tool a bar with a button for `onCollapse`.
