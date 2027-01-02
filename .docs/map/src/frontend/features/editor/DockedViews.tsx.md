# `src/frontend/features/editor/DockedViews.tsx`

Shows the views docked in a tab as tabs of that tab's side panel.

Consumes:
- The open views and their kinds from the snap-view system
- The side panel's pinned tabs

Provides:
- Each docked view's panel tab can be closed, which closes the view once its kind saved it, or floated again by click or drag

Facts:
- A view whose panel tab is not shown is reported as covered
- Outside a tab, for a view on the stage or for an unknown kind, nothing is shown

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](../../components/ui/snap-view/detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](FilePanel.tsx.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DockedViews`](#interface-DockedViews) | function | ×1 | ×1 |  | `src/frontend/features/editor/DockedViews.tsx:28-36` |

<a id="interface-DockedViews"></a>

**`DockedViews`** · `src/frontend/features/editor/DockedViews.tsx:28-36` · function · ×1 files · ×1 uses

```tsx
export function DockedViews()
```
