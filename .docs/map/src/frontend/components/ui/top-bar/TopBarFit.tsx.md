# `src/frontend/components/ui/top-bar/TopBarFit.tsx`

What a conversation's top bar tells its controls about the room it has: `TopBar` measures it, the surface provides it,…

## Directory

- [`src/frontend/components/ui/top-bar/`](../top-bar.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBar.tsx`](TopBar.tsx.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../../../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../../../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/TurnRail.tsx`](../../../features/conversation/TurnRail.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../../../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../../features/workbench/WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../../../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTopBarFit`](#interface-useTopBarFit) | function | ×4 | ×4 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-26` |
| [`BARRIER_TOP`](#interface-BARRIER_TOP) | constant | ×2 | ×2 | The barrier mode of the top bar: a surface below it starts here, as `top-*`, `pt-*` and in px: the bar's bottom (3.5 +… | `src/frontend/components/ui/top-bar/TopBarFit.tsx:47` |
| [`NO_TOP_BAR_FIT`](#interface-NO_TOP_BAR_FIT) | constant | ×2 | ×5 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:19` |
| [`TopBarExtra`](#interface-TopBarExtra) | function | ×2 | ×6 | Part of a control that collapses when the bar is short of room (`collapsed`). `TopBar` reads its natural and its… | `src/frontend/components/ui/top-bar/TopBarFit.tsx:32-40` |
| [`TopBarFit`](#interface-TopBarFit) | interface | ×2 | ×6 | How a conversation bar fits against the chat column it floats over, measured by `TopBar` (`adaptive`): | `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` |
| [`TopBarFitContext`](#interface-TopBarFitContext) | constant | ×2 | ×3 | The surrounding bar's fit; null outside a provider, where controls stay expanded. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:22` |
| [`roundedPageClip`](#interface-roundedPageClip) | function | ×2 | ×2 | `clip-path` of a box that pages or cards scroll through beneath the floating top bar: cut to a centered `width` (CSS… | `src/frontend/components/ui/top-bar/TopBarFit.tsx:61-64` |
| [`BARRIER_PAD`](#interface-BARRIER_PAD) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:48` |
| [`BARRIER_TOP_PX`](#interface-BARRIER_TOP_PX) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:49` |
| [`PAGE_CLASS`](#interface-PAGE_CLASS) | constant | ×1 | ×1 | The look of a page (Neovim, the rendered file) on a barrier surface: rounded, raised, clipping what scrolls inside it. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:53` |
| [`PAGE_GUTTER`](#interface-PAGE_GUTTER) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:50` |

<a id="interface-useTopBarFit"></a>

**`useTopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-26` · function · ×4 files · ×4 uses

```tsx
export function useTopBarFit(): TopBarFit | null
```

<a id="interface-BARRIER_TOP"></a>

**`BARRIER_TOP`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:47` · constant · ×2 files · ×2 uses

```tsx
export const BARRIER_TOP
```

The barrier mode of the top bar: a surface below it starts here, as `top-*`, `pt-*` and in px: the bar's bottom (3.5 + 2.5 rem/4)
plus the 14 px gap the bar keeps above itself. Pages keep `PAGE_GUTTER` (the sidebar's 20 px) to the sides and the bottom.
The classes stay literals, Tailwind cannot read computed ones.

<a id="interface-NO_TOP_BAR_FIT"></a>

**`NO_TOP_BAR_FIT`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:19` · constant · ×2 files · ×5 uses

```tsx
export const NO_TOP_BAR_FIT: TopBarFit
```

<a id="interface-TopBarExtra"></a>

**`TopBarExtra`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:32-40` · function · ×2 files · ×6 uses

```tsx
export function TopBarExtra({ collapsed, children }: { collapsed: boolean; children: ReactNode })
```

Part of a control that collapses when the bar is short of room (`collapsed`). `TopBar` reads its natural and its current width,
so it knows what collapsing would gain without having to expand it first.

<a id="interface-TopBarFit"></a>

**`TopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` · interface · ×2 files · ×6 uses

```tsx
export interface TopBarFit
```

How a conversation bar fits against the chat column it floats over, measured by `TopBar` (`adaptive`):
- `left` / `right`: the full model name / context readout would cover the column, so they collapse (the model's icon, the share `15%`)
- `card`: even collapsed they would cover it, so the bar becomes a composer-style card above the content and shows everything in full

<a id="interface-TopBarFitContext"></a>

**`TopBarFitContext`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:22` · constant · ×2 files · ×3 uses

```tsx
export const TopBarFitContext
```

The surrounding bar's fit; null outside a provider, where controls stay expanded.

<a id="interface-roundedPageClip"></a>

**`roundedPageClip`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:61-64` · function · ×2 files · ×2 uses

```tsx
export function roundedPageClip(width: string, { roundBottom = true, radius = "var(--radius-2xl)" }: { roundBottom?: boolean; radius?: string } = {}): string
```

`clip-path` of a box that pages or cards scroll through beneath the floating top bar: cut to a centered `width` (CSS length)
with rounded corners, so what scrolls past the box's top edge vanishes behind a rounded edge. Shared by the workbench's rendered
pane and the conversation column, so both look the same; `roundBottom` false keeps the bottom corners square, `radius` matches
the corners to what scrolls through (the conversation's cards).

<a id="interface-BARRIER_PAD"></a>

**`BARRIER_PAD`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:48` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_PAD
```

<a id="interface-BARRIER_TOP_PX"></a>

**`BARRIER_TOP_PX`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:49` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_TOP_PX
```

<a id="interface-PAGE_CLASS"></a>

**`PAGE_CLASS`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:53` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_CLASS
```

The look of a page (Neovim, the rendered file) on a barrier surface: rounded, raised, clipping what scrolls inside it.

<a id="interface-PAGE_GUTTER"></a>

**`PAGE_GUTTER`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:50` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_GUTTER
```
