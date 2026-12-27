# `src/frontend/components/ui/top-bar/TopBar.tsx`

The floating one-row top bar, which shrinks or turns into a card so it does not cover the conversation.

Consumes:
- The first visible turn card under the bar and the fit context's names

Provides:
- The bar with left, center and right groups, and its two control containers
- A reported fit for adaptive bars

Facts:
- The fit is measured from the main area's edges and collapsed widths, so it does not depend on the current fit
- Besides resize observation it re-measures on DOM mutations, transition and animation ends, and again 400 ms after the last change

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
| [`TopBarPill`](#interface-TopBarPill) | function | ×4 | ×41 | Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a… | `src/frontend/components/ui/top-bar/TopBar.tsx:194-198` |
| [`TopBar`](#interface-TopBar) | function | ×1 | ×1 | Single-row app toolbar floating over the workspace, so content scrolls on underneath it. | `src/frontend/components/ui/top-bar/TopBar.tsx:162-189` |
| [`TopBarTransparent`](#interface-TopBarTransparent) | function | ×1 | ×11 | Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot.… | `src/frontend/components/ui/top-bar/TopBar.tsx:201-203` |

<a id="interface-TopBarPill"></a>

**`TopBarPill`** · `src/frontend/components/ui/top-bar/TopBar.tsx:194-198` · function · ×4 files · ×41 uses

```tsx
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean })
```

Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a portal slot.

<a id="interface-TopBar"></a>

**`TopBar`** · `src/frontend/components/ui/top-bar/TopBar.tsx:162-189` · function · ×1 files · ×1 uses

```tsx
export function TopBar({ left, center, right, raised = false, adaptive = false, isShown = true, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
  raised?: boolean
  adaptive?: boolean
  /** Whether its tab is the one on screen: that bar is the CSS anchor `--top-bar`, which the find bar hangs below. */
  isShown?: boolean
  onFit?: (fit: TopBarFit) => void
})
```

Single-row app toolbar floating over the workspace, so content scrolls on underneath it.

Wrap every control in one of two containers:
- `TopBarPill` -> solid page-colored pill, for selectors and readouts (model, reasoning, tokens)
- `TopBarTransparent` -> no backing, for icon toggles (sidebar expanders, wide mode)

Examples
--------
>>> <TopBar
...   left={<>
...     <TopBarTransparent>{sidebarToggle}</TopBarTransparent>
...     <TopBarPill><ModelDropdown … /></TopBarPill>
...   </>}
...   right={<TopBarPill><ChatContextUsage … /></TopBarPill>}
... />

`center` sits in the middle of the bar between two equal side columns, so it stays centered and the left and right items
keep their places. Only when a side outgrows its half does the middle move over. Such a bar is a size container: below 620 px its
gaps tighten, and its caller hides what can be spared (`@max-[620px]:hidden`), so nothing overlaps beside an open side panel.

`adaptive` (a conversation's bar) fits the bar against the cards under it, see `TopBarFit`, and reports it to `onFit`:
1. Nothing covers the column: the bar floats as it is.
2. Names would: the model name and the context collapse and the pills get a brighter fill (`data-fit="compact"`).
3. Even collapsed they would: the bar keeps only its pills, in full and without a card behind them (`data-fit="card"`).
   The surface below starts under the bar and the column clips its cards there with an edge rounded like their corners, so nothing scrolls under the controls.

<a id="interface-TopBarTransparent"></a>

**`TopBarTransparent`** · `src/frontend/components/ui/top-bar/TopBar.tsx:201-203` · function · ×1 files · ×11 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot. `fitIgnore` marks one that is invisible until hovered, so `TopBar` does not count its room.
