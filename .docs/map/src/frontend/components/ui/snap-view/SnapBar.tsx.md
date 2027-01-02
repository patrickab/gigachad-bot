# `src/frontend/components/ui/snap-view/SnapBar.tsx`

Title bar of a view that floats, is docked in the left sidebar or lies on the stage, used to drag and close it.

Consumes:
- The view's kind for its title and noun, and the key scope handle
- The save-aware close of a view kind

Provides:
- The bar with the view's name, a leading slot, the caller's extra buttons and close
- The bar button style

Facts:
- Close runs the kind's `save` first: the view stays when it is refused, and `onClosed` is called only once the view closed
- A press on a button does not start a drag

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)

## Imported by

- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](Stage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BarButton`](#interface-BarButton) | function | ×3 | ×8 |  | `src/frontend/components/ui/snap-view/SnapBar.tsx:10-16` |
| [`SnapBar`](#interface-SnapBar) | function | ×3 | ×6 | The bar with the view's name, `leading` at its left, `children` and close at its right. `onPress` hears of a press… | `src/frontend/components/ui/snap-view/SnapBar.tsx:19-37` |

<a id="interface-BarButton"></a>

**`BarButton`** · `src/frontend/components/ui/snap-view/SnapBar.tsx:10-16` · function · ×3 files · ×8 uses

```tsx
export function BarButton({ icon: Icon, label, onClick, isPressed }: { icon: LucideIcon; label: string; onClick: () => void; isPressed?: boolean })
```

<a id="interface-SnapBar"></a>

**`SnapBar`** · `src/frontend/components/ui/snap-view/SnapBar.tsx:19-37` · function · ×3 files · ×6 uses

```tsx
export function SnapBar({ view, kind, onPress, onClosed, leading, children }: { view: OpenView; kind: SnapViewKind; onPress: (event: PointerEvent<HTMLElement>) => void; onClosed?: () => void; leading?: ReactNode; children: ReactNode })
```

The bar with the view's name, `leading` at its left, `children` and close at its right. `onPress` hears of a press beside the buttons.
