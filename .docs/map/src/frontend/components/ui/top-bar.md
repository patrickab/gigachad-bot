# `src/frontend/components/ui/top-bar`

?

## Parent

- [`src/frontend/components/ui/`](../ui.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`TopBar.tsx`](top-bar/TopBar.tsx.md)           | The floating one-row top bar, which shrinks or turns into a card so it does not cover the conversation. |
| [`TopBarFit.tsx`](top-bar/TopBarFit.tsx.md)     | What a conversation's top bar tells its controls about the room it has: `TopBar` measures it, the surface provides it,… |
| [`TopBarSlots.tsx`](top-bar/TopBarSlots.tsx.md) | Named slots in a top bar: the bar registers its elements, the surface under it portals its controls into them. |

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/chat/`](../../features/chat.md)
- [`src/frontend/features/conversation/`](../../features/conversation.md)
- [`src/frontend/features/editor/`](../../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../../features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](../../features/editor/canvas.md)
- [`src/frontend/features/editor/pdf/`](../../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../../features/factory.md)
- [`src/frontend/features/notebook/`](../../features/notebook.md)
- [`src/frontend/features/pi/`](../../features/pi.md)
- [`src/frontend/features/settings/`](../../features/settings.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InTopBar`](top-bar/TopBarSlots.tsx.md#interface-InTopBar) | function | ×8 | ×26 | Renders `children` into the `name` slot, or nothing while that slot is not mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:53-56` |
| [`TopBarSlotProvider`](top-bar/TopBarSlots.tsx.md#interface-TopBarSlotProvider) | function | ×5 | ×10 | A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer… | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:24-32` |
| [`TopBarPill`](top-bar/TopBar.tsx.md#interface-TopBarPill) | function | ×4 | ×41 | Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a… | `src/frontend/components/ui/top-bar/TopBar.tsx:194-198` |
| [`TopBarSlot`](top-bar/TopBarSlots.tsx.md#interface-TopBarSlot) | function | ×4 | ×44 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:35-39` |
| [`useTopBarFit`](top-bar/TopBarFit.tsx.md#interface-useTopBarFit) | function | ×4 | ×4 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-26` |
| [`useTopBarSlot`](top-bar/TopBarSlots.tsx.md#interface-useTopBarSlot) | function | ×3 | ×9 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:42-44` |
| [`BARRIER_TOP`](top-bar/TopBarFit.tsx.md#interface-BARRIER_TOP) | constant | ×2 | ×2 | The barrier mode of the top bar: a surface below it starts here, as `top-*`, `pt-*` and in px: the bar's bottom (3.5 +… | `src/frontend/components/ui/top-bar/TopBarFit.tsx:47` |
| [`TopBarExtra`](top-bar/TopBarFit.tsx.md#interface-TopBarExtra) | function | ×2 | ×6 | Part of a control that collapses when the bar is short of room (`collapsed`). `TopBar` reads its natural and its… | `src/frontend/components/ui/top-bar/TopBarFit.tsx:32-40` |
| [`roundedPageClip`](top-bar/TopBarFit.tsx.md#interface-roundedPageClip) | function | ×2 | ×2 | `clip-path` of a box that pages or cards scroll through beneath the floating top bar: cut to a centered `width` (CSS… | `src/frontend/components/ui/top-bar/TopBarFit.tsx:61-64` |
| [`useHasTopBarSlot`](top-bar/TopBarSlots.tsx.md#interface-useHasTopBarSlot) | function | ×2 | ×2 | Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:47-50` |
| [`BARRIER_PAD`](top-bar/TopBarFit.tsx.md#interface-BARRIER_PAD) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:48` |
| [`BARRIER_TOP_PX`](top-bar/TopBarFit.tsx.md#interface-BARRIER_TOP_PX) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:49` |
| [`NO_TOP_BAR_FIT`](top-bar/TopBarFit.tsx.md#interface-NO_TOP_BAR_FIT) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:19` |
| [`PAGE_CLASS`](top-bar/TopBarFit.tsx.md#interface-PAGE_CLASS) | constant | ×1 | ×1 | The look of a page (Neovim, the rendered file) on a barrier surface: rounded, raised, clipping what scrolls inside it. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:53` |
| [`PAGE_GUTTER`](top-bar/TopBarFit.tsx.md#interface-PAGE_GUTTER) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:50` |
| [`TopBar`](top-bar/TopBar.tsx.md#interface-TopBar) | function | ×1 | ×1 | Single-row app toolbar floating over the workspace, so content scrolls on underneath it. | `src/frontend/components/ui/top-bar/TopBar.tsx:162-189` |
| [`TopBarFit`](top-bar/TopBarFit.tsx.md#interface-TopBarFit) | interface | ×1 | ×1 | How a conversation bar fits against the chat column it floats over, measured by `TopBar` (`adaptive`): | `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` |
| [`TopBarFitContext`](top-bar/TopBarFit.tsx.md#interface-TopBarFitContext) | constant | ×1 | ×2 | The surrounding bar's fit; null outside a provider, where controls stay expanded. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:22` |
| [`TopBarTransparent`](top-bar/TopBar.tsx.md#interface-TopBarTransparent) | function | ×1 | ×11 | Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot.… | `src/frontend/components/ui/top-bar/TopBar.tsx:201-203` |

**`InTopBar`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:53-56` · function · ×8 files · ×26 uses

```tsx
export function InTopBar({ name, children }: { name: TopBarSlotName; children: ReactNode })
```

Renders `children` into the `name` slot, or nothing while that slot is not mounted.

**`TopBarSlotProvider`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:24-32` · function · ×5 files · ×10 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer ones.

**`TopBarPill`** · `src/frontend/components/ui/top-bar/TopBar.tsx:194-198` · function · ×4 files · ×41 uses

```tsx
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean })
```

Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a portal slot.

**`TopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:35-39` · function · ×4 files · ×44 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

**`useTopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-26` · function · ×4 files · ×4 uses

```tsx
export function useTopBarFit(): TopBarFit | null
```

**`useTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:42-44` · function · ×3 files · ×9 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

**`BARRIER_TOP`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:47` · constant · ×2 files · ×2 uses

```tsx
export const BARRIER_TOP
```

The barrier mode of the top bar: a surface below it starts here, as `top-*`, `pt-*` and in px: the bar's bottom (3.5 + 2.5 rem/4)
plus the 14 px gap the bar keeps above itself. Pages keep `PAGE_GUTTER` (the sidebar's 20 px) to the sides and the bottom.
The classes stay literals, Tailwind cannot read computed ones.

**`TopBarExtra`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:32-40` · function · ×2 files · ×6 uses

```tsx
export function TopBarExtra({ collapsed, children }: { collapsed: boolean; children: ReactNode })
```

Part of a control that collapses when the bar is short of room (`collapsed`). `TopBar` reads its natural and its current width,
so it knows what collapsing would gain without having to expand it first.

**`roundedPageClip`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:61-64` · function · ×2 files · ×2 uses

```tsx
export function roundedPageClip(width: string, { roundBottom = true, radius = "var(--radius-2xl)" }: { roundBottom?: boolean; radius?: string } = {}): string
```

`clip-path` of a box that pages or cards scroll through beneath the floating top bar: cut to a centered `width` (CSS length)
with rounded corners, so what scrolls past the box's top edge vanishes behind a rounded edge. Shared by the workbench's rendered
pane and the conversation column, so both look the same; `roundBottom` false keeps the bottom corners square, `radius` matches
the corners to what scrolls through (the conversation's cards).

**`useHasTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:47-50` · function · ×2 files · ×2 uses

```tsx
export function useHasTopBarSlot(...names: TopBarSlotName[]): boolean
```

Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar.

**`BARRIER_PAD`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:48` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_PAD
```

**`BARRIER_TOP_PX`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:49` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_TOP_PX
```

**`NO_TOP_BAR_FIT`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const NO_TOP_BAR_FIT: TopBarFit
```

**`PAGE_CLASS`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:53` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_CLASS
```

The look of a page (Neovim, the rendered file) on a barrier surface: rounded, raised, clipping what scrolls inside it.

**`PAGE_GUTTER`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:50` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_GUTTER
```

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

**`TopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` · interface · ×1 files · ×1 uses

```tsx
export interface TopBarFit
```

How a conversation bar fits against the chat column it floats over, measured by `TopBar` (`adaptive`):
- `left` / `right`: the full model name / context readout would cover the column, so they collapse (the model's icon, the share `15%`)
- `card`: even collapsed they would cover it, so the bar becomes a composer-style card above the content and shows everything in full

**`TopBarFitContext`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:22` · constant · ×1 files · ×2 uses

```tsx
export const TopBarFitContext
```

The surrounding bar's fit; null outside a provider, where controls stay expanded.

**`TopBarTransparent`** · `src/frontend/components/ui/top-bar/TopBar.tsx:201-203` · function · ×1 files · ×11 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot. `fitIgnore` marks one that is invisible until hovered, so `TopBar` does not count its room.
