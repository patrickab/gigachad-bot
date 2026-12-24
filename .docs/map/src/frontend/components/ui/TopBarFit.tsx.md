# `src/frontend/components/ui/TopBarFit.tsx`

Shared rules for a conversation's top bar: how its controls collapse and where pages below it start.

The bar floats over the chat column; when it would cover the text, its controls shorten themselves. The bar measures the fit and the app shell's workspace surface provides it; this file holds what both sides share, so features need not depend on the navigation code.

Consumes:
- The fit measured by the top bar in the navigation feature and provided by the app shell's workspace surface

Provides:
- The current fit for a control, or null outside a bar, where the control decides for itself
- A collapsible label the bar can measure without expanding it
- Page offsets, page look and the rounded clip for content scrolling under the bar, shared by the workbench and the conversation

Invariants:
- The collapsible label keeps its inner and outer data attributes: the bar reads its natural and current width through them
- The barrier offsets equal the bar's bottom plus its gap: a change of the bar's height must change them
- The PDF pane keeps the clip's default corner radius, the conversation passes its cards' radius

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/navigation/TopBar.tsx`](../../features/navigation/TopBar.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../features/workbench/WorkbenchFrame.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useTopBarFit`](#interface-useTopBarFit) | function | ×4 | ×4 |  | `src/frontend/components/ui/TopBarFit.tsx:23-25` |
| [`BARRIER_TOP`](#interface-BARRIER_TOP) | constant | ×2 | ×2 | The barrier mode of the top bar: a surface below it starts here, as `top-*` and `pt-*`: the bar's bottom (3.5 + 2.5… | `src/frontend/components/ui/TopBarFit.tsx:45` |
| [`NO_TOP_BAR_FIT`](#interface-NO_TOP_BAR_FIT) | constant | ×2 | ×5 |  | `src/frontend/components/ui/TopBarFit.tsx:18` |
| [`TopBarExtra`](#interface-TopBarExtra) | function | ×2 | ×6 | Part of a control that collapses when the bar is short of room (`collapsed`). `TopBar` reads its natural and its… | `src/frontend/components/ui/TopBarFit.tsx:31-39` |
| [`TopBarFit`](#interface-TopBarFit) | interface | ×2 | ×6 | How a conversation bar fits against the chat column it floats over, measured by `TopBar` (`adaptive`): | `src/frontend/components/ui/TopBarFit.tsx:16` |
| [`TopBarFitContext`](#interface-TopBarFitContext) | constant | ×2 | ×3 | The surrounding bar's fit; null outside a provider, where controls decide for themselves. | `src/frontend/components/ui/TopBarFit.tsx:21` |
| [`roundedPageClip`](#interface-roundedPageClip) | function | ×2 | ×2 | `clip-path` of a box that pages or cards scroll through beneath the floating top bar: cut to a centered `width` (CSS… | `src/frontend/components/ui/TopBarFit.tsx:58-61` |
| [`BARRIER_PAD`](#interface-BARRIER_PAD) | constant | ×1 | ×2 |  | `src/frontend/components/ui/TopBarFit.tsx:46` |
| [`PAGE_CLASS`](#interface-PAGE_CLASS) | constant | ×1 | ×1 | The look of a page (Neovim, the rendered file) on a barrier surface: rounded, raised, clipping what scrolls inside it. | `src/frontend/components/ui/TopBarFit.tsx:50` |
| [`PAGE_GUTTER`](#interface-PAGE_GUTTER) | constant | ×1 | ×1 |  | `src/frontend/components/ui/TopBarFit.tsx:47` |

<a id="interface-useTopBarFit"></a>

**`useTopBarFit`** · `src/frontend/components/ui/TopBarFit.tsx:23-25` · function · ×4 files · ×4 uses

```tsx
export function useTopBarFit(): TopBarFit | null
```

<a id="interface-BARRIER_TOP"></a>

**`BARRIER_TOP`** · `src/frontend/components/ui/TopBarFit.tsx:45` · constant · ×2 files · ×2 uses

```tsx
export const BARRIER_TOP
```

The barrier mode of the top bar: a surface below it starts here, as `top-*` and `pt-*`: the bar's bottom (3.5 + 2.5 rem/4)
plus the 14 px gap the bar keeps above itself. Pages keep `PAGE_GUTTER` (the sidebar's 20 px) to the sides and the bottom.

<a id="interface-NO_TOP_BAR_FIT"></a>

**`NO_TOP_BAR_FIT`** · `src/frontend/components/ui/TopBarFit.tsx:18` · constant · ×2 files · ×5 uses

```tsx
export const NO_TOP_BAR_FIT: TopBarFit
```

<a id="interface-TopBarExtra"></a>

**`TopBarExtra`** · `src/frontend/components/ui/TopBarFit.tsx:31-39` · function · ×2 files · ×6 uses

```tsx
export function TopBarExtra({ collapsed, children }: { collapsed: boolean; children: ReactNode })
```

Part of a control that collapses when the bar is short of room (`collapsed`). `TopBar` reads its natural and its current width,
so it knows what collapsing would gain without having to expand it first.

<a id="interface-TopBarFit"></a>

**`TopBarFit`** · `src/frontend/components/ui/TopBarFit.tsx:16` · interface · ×2 files · ×6 uses

```tsx
export interface TopBarFit
```

How a conversation bar fits against the chat column it floats over, measured by `TopBar` (`adaptive`):
- `left` / `right`: the full model name / context readout would cover the column, so they collapse (the model's icon, the share `15%`)
- `card`: even collapsed they would cover it, so the bar becomes a composer-style card above the content and shows everything in full

<a id="interface-TopBarFitContext"></a>

**`TopBarFitContext`** · `src/frontend/components/ui/TopBarFit.tsx:21` · constant · ×2 files · ×3 uses

```tsx
export const TopBarFitContext
```

The surrounding bar's fit; null outside a provider, where controls decide for themselves.

<a id="interface-roundedPageClip"></a>

**`roundedPageClip`** · `src/frontend/components/ui/TopBarFit.tsx:58-61` · function · ×2 files · ×2 uses

```tsx
export function roundedPageClip(width: string, { roundBottom = true, radius = "var(--radius-2xl)" }: { roundBottom?: boolean; radius?: string } = {}): string
```

`clip-path` of a box that pages or cards scroll through beneath the floating top bar: cut to a centered `width` (CSS length)
with rounded corners, so what scrolls past the box's top edge vanishes behind a rounded edge. Shared by the workbench's rendered
pane and the conversation column, so both look the same; `roundBottom` false keeps the bottom corners square, `radius` matches
the corners to what scrolls through (the conversation's cards).

<a id="interface-BARRIER_PAD"></a>

**`BARRIER_PAD`** · `src/frontend/components/ui/TopBarFit.tsx:46` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_PAD
```

<a id="interface-PAGE_CLASS"></a>

**`PAGE_CLASS`** · `src/frontend/components/ui/TopBarFit.tsx:50` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_CLASS
```

The look of a page (Neovim, the rendered file) on a barrier surface: rounded, raised, clipping what scrolls inside it.

<a id="interface-PAGE_GUTTER"></a>

**`PAGE_GUTTER`** · `src/frontend/components/ui/TopBarFit.tsx:47` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_GUTTER
```
