# `src/frontend/components/ui/snap-view/SnapBar.tsx`

Title bar of a floating view or one docked in the left sidebar, used to drag and close it.

Consumes:
- The view's kind for its title and controls, and the key scope handle

Provides:
- The bar with title, controls of the content, extra buttons and close
- The bar button style

Facts:
- A press on a button does not start a drag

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
- [`src/frontend/components/ui/snap-view/Stage.tsx`](Stage.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../../../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BarButton`](#interface-BarButton) | function | ×4 | ×9 |  | `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` |
| [`SnapBar`](#interface-SnapBar) | function | ×3 | ×6 | The bar with the view's name, `leading` at its left, `children` and close at its right. `onPress` hears of a press… | `src/frontend/components/ui/snap-view/SnapBar.tsx:20-39` |

<a id="interface-BarButton"></a>

**`BarButton`** · `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` · function · ×4 files · ×9 uses

```tsx
export function BarButton({ icon: Icon, label, onClick, isPressed }: { icon: LucideIcon; label: string; onClick: () => void; isPressed?: boolean })
```

<a id="interface-SnapBar"></a>

**`SnapBar`** · `src/frontend/components/ui/snap-view/SnapBar.tsx:20-39` · function · ×3 files · ×6 uses

```tsx
export function SnapBar({ view, kind, onPress, onClosed, leading, children }: { view: OpenView; kind: SnapViewKind; onPress: (event: PointerEvent<HTMLElement>) => void; onClosed?: () => void; leading?: ReactNode; children: ReactNode })
```

The bar with the view's name, `leading` at its left, `children` and close at its right. `onPress` hears of a press beside the buttons.
