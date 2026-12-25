# `src/frontend/features/navigation/TopBar.tsx`

The toolbar floating over the workspace, which shrinks its controls when they would cover the chat.

Content scrolls underneath the bar, so a conversation's bar measures itself against the chat cards. It reports one of three fits: everything shown, names collapsed, or the content starting below the bar.

Consumes:
- Markup marks in the main area: `[data-turn-key] > .gc-turn` for chat cards, `data-extra-outer` and `data-extra-inner` for collapsible parts, `data-fit-ignore` for controls hidden until hover
- The current fit through its context, fed back by the owner that receives the reported fit

Provides:
- The fit to its owner, only when it changes, and as `data-fit` on the header for styling
- The two containers every control goes in: a solid pill for selectors and readouts, a bare one for icon toggles

Invariants:
- The fit is computed from the main area's edges and the collapsed widths, never from the current layout, or it would oscillate
- It must sit inside a `<main>` element for the fit to be measured

Facts:
- The bar ignores pointer events so clicks between controls reach the content; each container turns them on again
- A mutation observer covers controls and cards that arrive later without resizing anything; it measures once per frame, since streaming answers mutate the area constantly
- A bar in a hidden tab keeps measuring and finds no visible card, so it reports the plain fit until the tab shows again
- A second measurement 400 ms after the last change catches cards that were still animating into place
- The padding and gap constants mirror the `px-3` and `gap-3` classes and must change with them

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/TopBarFit.tsx`](../../components/ui/TopBarFit.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../workbench/WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TopBarPill`](#interface-TopBarPill) | function | ×4 | ×27 | Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a… | `src/frontend/features/navigation/TopBar.tsx:191-195` |
| [`TopBar`](#interface-TopBar) | function | ×1 | ×1 | Single-row app toolbar floating over the workspace, so content scrolls on underneath it. | `src/frontend/features/navigation/TopBar.tsx:161-186` |
| [`TopBarTransparent`](#interface-TopBarTransparent) | function | ×1 | ×11 | Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot.… | `src/frontend/features/navigation/TopBar.tsx:198-200` |

<a id="interface-TopBarPill"></a>

**`TopBarPill`** · `src/frontend/features/navigation/TopBar.tsx:191-195` · function · ×4 files · ×27 uses

```tsx
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean })
```

Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a portal slot.

<a id="interface-TopBar"></a>

**`TopBar`** · `src/frontend/features/navigation/TopBar.tsx:161-186` · function · ×1 files · ×1 uses

```tsx
export function TopBar({ left, center, right, raised = false, adaptive = false, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
  raised?: boolean
  adaptive?: boolean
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
keep their places. Only when a side outgrows its half does the middle move over, nothing ever overlaps.

`adaptive` (a conversation's bar) fits the bar against the cards under it, see `TopBarFit`, and reports it to `onFit`:
1. Nothing covers the column: the bar floats as it is.
2. Names would: the model name and the context collapse and the pills get a brighter fill (`data-fit="compact"`).
3. Even collapsed they would: the bar keeps only its pills, in full and without a card behind them (`data-fit="card"`).
   The surface below starts under the bar and the column clips its cards there with an edge rounded like their corners, so nothing scrolls under the controls.

<a id="interface-TopBarTransparent"></a>

**`TopBarTransparent`** · `src/frontend/features/navigation/TopBar.tsx:198-200` · function · ×1 files · ×11 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot. `fitIgnore` marks one that is invisible until hovered, so `TopBar` does not count its room.
