# `src/frontend/components/ui/snap-view/SnapBar.tsx`

The bar above a floating or sidebar view: its name, the view's controls, dock buttons and close.

Consumes:
- The view's kind, its controls slot and the key scope of the frame

Provides:
- The bar by which a view is dragged, and the small bar button

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)

## Imported by

- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../../../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BarButton`](#interface-BarButton) | function | ×3 | ×6 | A button of the bar, drawn like the delete button of an image on the canvas. | `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` |
| [`SnapBar`](#interface-SnapBar) | function | ×2 | ×4 | The bar above a floating view or one in the left sidebar: dragged by it (`onPress`), with the buttons in `children` and… | `src/frontend/components/ui/snap-view/SnapBar.tsx:23-42` |

<a id="interface-BarButton"></a>

**`BarButton`** · `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` · function · ×3 files · ×6 uses

```tsx
export function BarButton({ icon: Icon, label, onClick, isPressed }: { icon: LucideIcon; label: string; onClick: () => void; isPressed?: boolean })
```

A button of the bar, drawn like the delete button of an image on the canvas.

<a id="interface-SnapBar"></a>

**`SnapBar`** · `src/frontend/components/ui/snap-view/SnapBar.tsx:23-42` · function · ×2 files · ×4 uses

```tsx
export function SnapBar({ view, kind, onPress, leading, children }: { view: OpenView; kind: SnapViewKind; onPress: (event: PointerEvent<HTMLElement>) => void; leading?: ReactNode; children: ReactNode })
```

The bar above a floating view or one in the left sidebar: dragged by it (`onPress`), with the buttons in `children` and close at its right, `leading` at its left.
Its grip holds the name and is as long as the name.
