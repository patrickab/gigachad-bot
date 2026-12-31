# `src/frontend/components/ui/top-bar/TopBar.tsx`

The floating one-row top bar, which shrinks or turns into a card so it does not cover the conversation.

Consumes:
- The first visible turn card under the bar and the fit context's names

Provides:
- The bar with left, center and right groups, and its two control containers
- A reported fit for adaptive bars
- From an adaptive bar in front, the width the chat needs, for the shared center layout

Facts:
- The fit is measured from the main area's edges and collapsed widths, so it does not depend on the current fit
- Besides resize observation it re-measures on DOM mutations, transition and animation ends, and when the bar is shown again
- A bar of zero width, as of a hidden tab, is not measured: it keeps its fit, which holds again when the tab comes back
- The control that may shrink is kept at least as wide as the context use only while its name takes that width: a wider box would count as needed room and the bar would switch to and fro

## Directory

- [`src/frontend/components/ui/top-bar/`](../top-bar.md)

## Imports

- [`src/frontend/components/ui/center.ts`](../center.ts.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](TopBarFit.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/canvas/CompanionCanvas.tsx`](../../../features/editor/canvas/CompanionCanvas.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TopBarPill`](#interface-TopBarPill) | function | ×2 | ×39 | A solid pill around selectors and readouts, hidden when empty. It keeps its size in a narrow bar unless it `canShrink`,… | `src/frontend/components/ui/top-bar/TopBar.tsx:207-211` |
| [`TopBar`](#interface-TopBar) | function | ×1 | ×1 | A toolbar floating over the workspace, whose content scrolls on underneath. Every control lies in a `TopBarPill` or a… | `src/frontend/components/ui/top-bar/TopBar.tsx:178-204` |
| [`TopBarTransparent`](#interface-TopBarTransparent) | function | ×1 | ×11 | Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for… | `src/frontend/components/ui/top-bar/TopBar.tsx:214-216` |

<a id="interface-TopBarPill"></a>

**`TopBarPill`** · `src/frontend/components/ui/top-bar/TopBar.tsx:207-211` · function · ×2 files · ×39 uses

```tsx
export function TopBarPill({ children, ref, canShrink = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; canShrink?: boolean })
```

A solid pill around selectors and readouts, hidden when empty. It keeps its size in a narrow bar unless it `canShrink`, which one per bar may.

<a id="interface-TopBar"></a>

**`TopBar`** · `src/frontend/components/ui/top-bar/TopBar.tsx:178-204` · function · ×1 files · ×1 uses

```tsx
export function TopBar({ left, center, right, adaptive = false, isShown = true, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
  adaptive?: boolean
  /** Whether its tab is in front: that bar is the CSS anchor `--top-bar`. */
  isShown?: boolean
  onFit?: (fit: TopBarFit) => void
})
```

A toolbar floating over the workspace, whose content scrolls on underneath. Every control lies in a `TopBarPill` or a `TopBarTransparent`.

- `center` stays in the middle until a side outgrows its half. The bar is a size container, so a caller can hide controls in a narrow one
- `adaptive`, a chat's bar: measured against the turn cards under it it reports the `TopBarFit` to `onFit`, which the caller provides as `TopBarFitContext`.
  In front it also says what room the chat needs (`centerNeeds`)

<a id="interface-TopBarTransparent"></a>

**`TopBarTransparent`** · `src/frontend/components/ui/top-bar/TopBar.tsx:214-216` · function · ×1 files · ×11 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for a control invisible until hovered: a narrow bar drops it.
