# `src/frontend/components/ui/top-bar/TopBar.tsx`

The floating one-row top bar, which shrinks or turns into a card so it does not cover the conversation.

Consumes:
- The first visible turn card under the bar and the fit context's names

Provides:
- The bar with left, center and right groups, and its two control containers
- A reported fit for adaptive bars

Facts:
- The fit is measured from the main area's edges and collapsed widths, so it does not depend on the current fit
- Besides resize observation it re-measures on DOM mutations, transition and animation ends, and when the bar is shown again

## Directory

- [`src/frontend/components/ui/top-bar/`](../top-bar.md)

## Imports

- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](TopBarFit.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/canvas/CompanionCanvas.tsx`](../../../features/editor/canvas/CompanionCanvas.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../../../features/notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../../features/workbench/WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TopBarPill`](#interface-TopBarPill) | function | ×4 | ×41 | A solid pill around selectors and readouts, hidden when empty. | `src/frontend/components/ui/top-bar/TopBar.tsx:157-161` |
| [`TopBar`](#interface-TopBar) | function | ×1 | ×1 | A toolbar floating over the workspace, whose content scrolls on underneath. Every control lies in a `TopBarPill` or a… | `src/frontend/components/ui/top-bar/TopBar.tsx:127-154` |
| [`TopBarTransparent`](#interface-TopBarTransparent) | function | ×1 | ×11 | Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for… | `src/frontend/components/ui/top-bar/TopBar.tsx:164-166` |

<a id="interface-TopBarPill"></a>

**`TopBarPill`** · `src/frontend/components/ui/top-bar/TopBar.tsx:157-161` · function · ×4 files · ×41 uses

```tsx
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean })
```

A solid pill around selectors and readouts, hidden when empty.

<a id="interface-TopBar"></a>

**`TopBar`** · `src/frontend/components/ui/top-bar/TopBar.tsx:127-154` · function · ×1 files · ×1 uses

```tsx
export function TopBar({ left, center, right, raised = false, adaptive = false, isShown = true, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
  raised?: boolean
  adaptive?: boolean
  /** Whether its tab is in front: that bar is the CSS anchor `--top-bar`. */
  isShown?: boolean
  onFit?: (fit: TopBarFit) => void
})
```

A toolbar floating over the workspace, whose content scrolls on underneath. Every control lies in a `TopBarPill` or a `TopBarTransparent`.

- `center` stays in the middle until a side outgrows its half. Such a bar is a size container, so a caller can hide controls in a narrow one
- `adaptive` measures the bar against the turn cards under it and reports the `TopBarFit` to `onFit`; the caller provides it as `TopBarFitContext`

<a id="interface-TopBarTransparent"></a>

**`TopBarTransparent`** · `src/frontend/components/ui/top-bar/TopBar.tsx:164-166` · function · ×1 files · ×11 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for a control invisible until hovered.
