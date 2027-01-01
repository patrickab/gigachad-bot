# `src/frontend/components/ui/top-bar`

The floating toolbar over a tab's content, which shrinks or turns into a card so it does not cover the conversation.

Content scrolls on underneath the bar, so the bar and the page below it have to agree on the room each gets. Chat, agent, editor, notebook and other desktop screens mount it.

A screen gives the bar its left, center and right controls, and what lies under it can render further controls into the bar's named slots. An adaptive bar measures what of it would cover the chat column, and the parts of controls marked as extra collapse. Pages start below the bar by the fixed offsets this directory exports.

## Where to change

- Change when the bar collapses its controls: `src/frontend/components/ui/top-bar/TopBar.tsx`, `src/frontend/components/ui/top-bar/TopBarFit.tsx`
- Change where a page starts below the bar or how it is clipped: `src/frontend/components/ui/top-bar/TopBarFit.tsx`
- Let the content under the bar put its own controls into it: `src/frontend/components/ui/top-bar/TopBarSlots.tsx`

## Parent

- [`src/frontend/components/ui/`](../ui.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`TopBar.tsx`](top-bar/TopBar.tsx.md)           | The floating one-row top bar, which shrinks or turns into a card so it does not cover the conversation. |
| [`TopBarFit.tsx`](top-bar/TopBarFit.tsx.md)     | Defines how a top bar and the page below share room: collapsing controls, page offset and clipping. |
| [`TopBarSlots.tsx`](top-bar/TopBarSlots.tsx.md) | Named places in a top bar into which the screen below renders its controls. |

## Imports from

- [`src/frontend/components/ui/`](../ui.md)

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
| [`InTopBar`](top-bar/TopBarSlots.tsx.md#interface-InTopBar) | function | ×9 | ×30 | Renders `children` into the `name` slot, or nothing while that slot is not mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:49-52` |
| [`TopBarSlotProvider`](top-bar/TopBarSlots.tsx.md#interface-TopBarSlotProvider) | function | ×5 | ×10 | A scope of slots: what lies inside sees only the slots registered inside. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:20-28` |
| [`TopBarSlot`](top-bar/TopBarSlots.tsx.md#interface-TopBarSlot) | function | ×4 | ×50 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:31-35` |
| [`useTopBarFit`](top-bar/TopBarFit.tsx.md#interface-useTopBarFit) | function | ×4 | ×4 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:19-21` |
| [`BARRIER_TOP`](top-bar/TopBarFit.tsx.md#interface-BARRIER_TOP) | constant | ×3 | ×3 | Where a page below the bar starts, as `top-*`, `pt-*` and in px. Literals, since Tailwind cannot read computed classes. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:35` |
| [`useTopBarSlot`](top-bar/TopBarSlots.tsx.md#interface-useTopBarSlot) | function | ×3 | ×9 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:38-40` |
| [`TopBarExtra`](top-bar/TopBarFit.tsx.md#interface-TopBarExtra) | function | ×2 | ×6 | Part of a control that collapses when the bar is short of room. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-32` |
| [`TopBarPill`](top-bar/TopBar.tsx.md#interface-TopBarPill) | function | ×2 | ×41 | A solid pill around selectors and readouts, hidden when empty. It keeps its size in a narrow bar unless it `canShrink`,… | `src/frontend/components/ui/top-bar/TopBar.tsx:207-211` |
| [`useHasTopBarSlot`](top-bar/TopBarSlots.tsx.md#interface-useHasTopBarSlot) | function | ×2 | ×2 | Whether every one of `names` has a mounted slot. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:43-46` |
| [`BARRIER_PAD`](top-bar/TopBarFit.tsx.md#interface-BARRIER_PAD) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:36` |
| [`BARRIER_TOP_PX`](top-bar/TopBarFit.tsx.md#interface-BARRIER_TOP_PX) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:37` |
| [`NO_TOP_BAR_FIT`](top-bar/TopBarFit.tsx.md#interface-NO_TOP_BAR_FIT) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:14` |
| [`PAGE_CLASS`](top-bar/TopBarFit.tsx.md#interface-PAGE_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:40` |
| [`PAGE_GUTTER`](top-bar/TopBarFit.tsx.md#interface-PAGE_GUTTER) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:38` |
| [`TopBar`](top-bar/TopBar.tsx.md#interface-TopBar) | function | ×1 | ×1 | A toolbar floating over the workspace, whose content scrolls on underneath. Every control lies in a `TopBarPill` or a… | `src/frontend/components/ui/top-bar/TopBar.tsx:178-204` |
| [`TopBarFit`](top-bar/TopBarFit.tsx.md#interface-TopBarFit) | interface | ×1 | ×1 | What of a bar would cover the chat column under it. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:12` |
| [`TopBarFitContext`](top-bar/TopBarFit.tsx.md#interface-TopBarFitContext) | constant | ×1 | ×2 | The surrounding bar's fit; null outside a bar, where controls stay expanded. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` |
| [`TopBarTransparent`](top-bar/TopBar.tsx.md#interface-TopBarTransparent) | function | ×1 | ×14 | Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for… | `src/frontend/components/ui/top-bar/TopBar.tsx:214-216` |
| [`roundedPageClip`](top-bar/TopBarFit.tsx.md#interface-roundedPageClip) | function | ×1 | ×1 | `clip-path` that cuts a box to a centered `width` (CSS length) with rounded corners. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:43-46` |

**`InTopBar`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:49-52` · function · ×9 files · ×30 uses

```tsx
export function InTopBar({ name, children }: { name: TopBarSlotName; children: ReactNode })
```

Renders `children` into the `name` slot, or nothing while that slot is not mounted.

**`TopBarSlotProvider`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:20-28` · function · ×5 files · ×10 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of slots: what lies inside sees only the slots registered inside.

**`TopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:31-35` · function · ×4 files · ×50 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

**`useTopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:19-21` · function · ×4 files · ×4 uses

```tsx
export function useTopBarFit(): TopBarFit | null
```

**`BARRIER_TOP`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:35` · constant · ×3 files · ×3 uses

```tsx
export const BARRIER_TOP
```

Where a page below the bar starts, as `top-*`, `pt-*` and in px. Literals, since Tailwind cannot read computed classes.

**`useTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:38-40` · function · ×3 files · ×9 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

**`TopBarExtra`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-32` · function · ×2 files · ×6 uses

```tsx
export function TopBarExtra({ collapsed, children }: { collapsed: boolean; children: ReactNode })
```

Part of a control that collapses when the bar is short of room.

**`TopBarPill`** · `src/frontend/components/ui/top-bar/TopBar.tsx:207-211` · function · ×2 files · ×41 uses

```tsx
export function TopBarPill({ children, ref, canShrink = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; canShrink?: boolean })
```

A solid pill around selectors and readouts, hidden when empty. It keeps its size in a narrow bar unless it `canShrink`, which one per bar may.

**`useHasTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:43-46` · function · ×2 files · ×2 uses

```tsx
export function useHasTopBarSlot(...names: TopBarSlotName[]): boolean
```

Whether every one of `names` has a mounted slot.

**`BARRIER_PAD`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:36` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_PAD
```

**`BARRIER_TOP_PX`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:37` · constant · ×1 files · ×1 uses

```tsx
export const BARRIER_TOP_PX
```

**`NO_TOP_BAR_FIT`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:14` · constant · ×1 files · ×1 uses

```tsx
export const NO_TOP_BAR_FIT: TopBarFit
```

**`PAGE_CLASS`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:40` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_CLASS
```

**`PAGE_GUTTER`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:38` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_GUTTER
```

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

**`TopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:12` · interface · ×1 files · ×1 uses

```tsx
export interface TopBarFit
```

What of a bar would cover the chat column under it.

- `left`, `right`: that side in full, so it collapses
- `card`: a side even collapsed, so the bar shows everything in full and the page starts below it

**`TopBarFitContext`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` · constant · ×1 files · ×2 uses

```tsx
export const TopBarFitContext
```

The surrounding bar's fit; null outside a bar, where controls stay expanded.

**`TopBarTransparent`** · `src/frontend/components/ui/top-bar/TopBar.tsx:214-216` · function · ×1 files · ×14 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for a control invisible until hovered: a narrow bar drops it.

**`roundedPageClip`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:43-46` · function · ×1 files · ×1 uses

```tsx
export function roundedPageClip(width: string, { roundBottom = true, radius = "var(--radius-2xl)" }: { roundBottom?: boolean; radius?: string } = {}): string
```

`clip-path` that cuts a box to a centered `width` (CSS length) with rounded corners.
