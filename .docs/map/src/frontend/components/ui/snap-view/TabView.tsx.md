# `src/frontend/components/ui/snap-view/TabView.tsx`

Shows a floating view as the content of a tab.

Consumes:
- The view kind's render and title, the tab context and the open views registry

Provides:
- Navigating and closing the view in its tab, where closing gives the tab back to its chat

Facts:
- The view's name is stored on the tab item so that lists name it without mounting it
- An item of a kind that no longer exists shows a notice

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/ErrorBoundary.tsx`](../ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabView`](#interface-TabView) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/TabView.tsx:33-38` |

<a id="interface-TabView"></a>

**`TabView`** · `src/frontend/components/ui/snap-view/TabView.tsx:33-38` · function · ×1 files · ×1 uses

```tsx
export function TabView({ item }: { item: WorkspaceItem })
```
