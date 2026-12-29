# `src/frontend/components/ui/top-bar/TopBarFit.tsx`

Defines how a top bar and the page below share room: collapsing controls, page offset and clipping.

Provides:
- The fit context, the collapsible part of a control, the page offset classes and the rounded page clip

Invariants:
- The offset classes and the pixel value state the same height, written as literals since Tailwind cannot read computed classes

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
| [`useTopBarFit`](#interface-useTopBarFit) | function | ×4 | ×4 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:19-21` |
| [`BARRIER_TOP`](#interface-BARRIER_TOP) | constant | ×2 | ×2 | Where a page below the bar starts, as `top-*`, `pt-*` and in px. Literals, since Tailwind cannot read computed classes. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:35` |
| [`NO_TOP_BAR_FIT`](#interface-NO_TOP_BAR_FIT) | constant | ×2 | ×5 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:14` |
| [`TopBarExtra`](#interface-TopBarExtra) | function | ×2 | ×6 | Part of a control that collapses when the bar is short of room. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-32` |
| [`TopBarFit`](#interface-TopBarFit) | interface | ×2 | ×7 | What of a bar would cover the chat column under it. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:12` |
| [`TopBarFitContext`](#interface-TopBarFitContext) | constant | ×2 | ×3 | The surrounding bar's fit; null outside a bar, where controls stay expanded. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` |
| [`roundedPageClip`](#interface-roundedPageClip) | function | ×2 | ×2 | `clip-path` that cuts a box to a centered `width` (CSS length) with rounded corners. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:43-46` |
| [`BARRIER_PAD`](#interface-BARRIER_PAD) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:36` |
| [`BARRIER_TOP_PX`](#interface-BARRIER_TOP_PX) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:37` |
| [`PAGE_CLASS`](#interface-PAGE_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:40` |
| [`PAGE_GUTTER`](#interface-PAGE_GUTTER) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:38` |

<a id="interface-useTopBarFit"></a>

**`useTopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:19-21` · function · ×4 files · ×4 uses

```tsx
export function useTopBarFit(): TopBarFit | null
```

<a id="interface-BARRIER_TOP"></a>

**`BARRIER_TOP`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:35` · constant · ×2 files · ×2 uses

```tsx
export const BARRIER_TOP
```

Where a page below the bar starts, as `top-*`, `pt-*` and in px. Literals, since Tailwind cannot read computed classes.

<a id="interface-NO_TOP_BAR_FIT"></a>

**`NO_TOP_BAR_FIT`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:14` · constant · ×2 files · ×5 uses

```tsx
export const NO_TOP_BAR_FIT: TopBarFit
```

<a id="interface-TopBarExtra"></a>

**`TopBarExtra`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-32` · function · ×2 files · ×6 uses

```tsx
export function TopBarExtra({ collapsed, children }: { collapsed: boolean; children: ReactNode })
```

Part of a control that collapses when the bar is short of room.

<a id="interface-TopBarFit"></a>

**`TopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:12` · interface · ×2 files · ×7 uses

```tsx
export interface TopBarFit
```

What of a bar would cover the chat column under it.

- `left`, `right`: that side in full, so it collapses
- `card`: a side even collapsed, so the bar shows everything in full and the page starts below it

<a id="interface-TopBarFitContext"></a>

**`TopBarFitContext`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` · constant · ×2 files · ×3 uses

```tsx
export const TopBarFitContext
```

The surrounding bar's fit; null outside a bar, where controls stay expanded.

<a id="interface-roundedPageClip"></a>

**`roundedPageClip`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:43-46` · function · ×2 files · ×2 uses

```tsx
export function roundedPageClip(width: string, { roundBottom = true, radius = "var(--radius-2xl)" }: { roundBottom?: boolean; radius?: string } = {}): string
```

`clip-path` that cuts a box to a centered `width` (CSS length) with rounded corners.

<a id="interface-BARRIER_PAD"></a>

**`BARRIER_PAD`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:36` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_PAD
```

<a id="interface-BARRIER_TOP_PX"></a>

**`BARRIER_TOP_PX`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:37` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_TOP_PX
```

<a id="interface-PAGE_CLASS"></a>

**`PAGE_CLASS`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:40` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_CLASS
```

<a id="interface-PAGE_GUTTER"></a>

**`PAGE_GUTTER`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:38` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_GUTTER
```
