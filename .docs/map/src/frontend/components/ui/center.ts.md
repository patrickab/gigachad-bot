# `src/frontend/components/ui/center.ts`

The room of the center between the two sidebars: it is wide enough to work in, or a sidebar takes its place whole.

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/CenterCard.tsx`](CenterCard.tsx.md)
- [`src/frontend/components/ui/CoverCenterButton.tsx`](CoverCenterButton.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](SidePanel.tsx.md)
- [`src/frontend/components/ui/SidebarTakeover.tsx`](SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](snap-view/Stage.tsx.md)
- [`src/frontend/components/ui/snap-view/magnet.ts`](snap-view/magnet.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](snap-view/sidebarTools.ts.md)
- [`src/frontend/components/ui/top-bar/TopBar.tsx`](top-bar/TopBar.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/terminalSlot.ts`](../../features/editor/terminalSlot.ts.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/workbench/JoinedHalves.tsx`](../../features/workbench/JoinedHalves.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../features/workbench/WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/arrangement.ts`](../../features/workbench/arrangement.ts.md)
- [`src/frontend/features/workbench/useScaledWhileResizing.ts`](../../features/workbench/useScaledWhileResizing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`centerNeeds`](#interface-centerNeeds) | constant | ×5 | ×5 | What the chat in front needs: its top bar with the model name at its shortest. Measured by that bar, this until there… | `src/frontend/components/ui/center.ts:9` |
| [`isResizing`](#interface-isResizing) | constant | ×5 | ×12 | While the user drags the edge of a sidebar or the seam between document and editor. | `src/frontend/components/ui/center.ts:77` |
| [`rightPanel`](#interface-rightPanel) | constant | ×5 | ×6 | The side panel of the tab in front, null before there is one. | `src/frontend/components/ui/center.ts:30-38` |
| [`MIN_CONTENT_PX`](#interface-MIN_CONTENT_PX) | constant | ×4 | ×4 | Narrowest document or canvas in the left sidebar. | `src/frontend/components/ui/center.ts:11` |
| [`BARLESS_CLASS`](#interface-BARLESS_CLASS) | constant | ×3 | ×4 | Hides a bar of such a view. Touch keeps it: it has no key to close the view with. | `src/frontend/components/ui/center.ts:47` |
| [`SNAP_OUT_PX`](#interface-SNAP_OUT_PX) | constant | ×3 | ×4 | Pointer travel that pulls it off again: longer, so that a snap holds against a trembling hand. | `src/frontend/components/ui/center.ts:64` |
| [`centerYield`](#interface-centerYield) | constant | ×3 | ×4 | Runs when the user pushes the sidebar of this side over the center, in place of covering it. Null: the sidebar covers… | `src/frontend/components/ui/center.ts:59` |
| [`isSidebarBeside`](#interface-isSidebarBeside) | constant | ×3 | ×4 | The left sidebar lies open beside the center. A right panel dragged over the center then meets it, and both look like… | `src/frontend/components/ui/center.ts:41` |
| [`leftCover`](#interface-leftCover) | constant | ×3 | ×4 | The left sidebar while it holds content, else null. | `src/frontend/components/ui/center.ts:27` |
| [`MIN_PANEL_PX`](#interface-MIN_PANEL_PX) | constant | ×2 | ×2 | Narrowest right panel beside the center. | `src/frontend/components/ui/center.ts:17` |
| [`centerGrowth`](#interface-centerGrowth) | constant | ×2 | ×4 | How much wider the center gets until the left sidebar reaches the place it eases to: negative while that opens, 0 at… | `src/frontend/components/ui/center.ts:44` |
| [`isGliding`](#interface-isGliding) | constant | ×2 | ×3 | While parts glide to new places the sidebars take their widths at once: easing too, they would move the places the… | `src/frontend/components/ui/center.ts:74` |
| [`sidebarContentWidth`](#interface-sidebarContentWidth) | function | ×2 | ×2 | Width of content in the left sidebar: `share` of both, within what fits beside the center. | `src/frontend/components/ui/center.ts:13-15` |
| [`stretched`](#interface-stretched) | function | ×2 | ×4 | How far the rubber band gives way to a pull: easily at first, then ever less. | `src/frontend/components/ui/center.ts:69-71` |
| [`uncoverCenter`](#interface-uncoverCenter) | function | ×2 | ×3 | Bring the center back into view, with `isCenteredKept` not from under a centered tab. Tells whether it was covered. | `src/frontend/components/ui/center.ts:50-56` |
| [`SNAP_IN_PX`](#interface-SNAP_IN_PX) | constant | ×1 | ×1 | Pointer travel past the center's narrowest width at which a sidebar snaps over it, while still held. | `src/frontend/components/ui/center.ts:62` |

<a id="interface-centerNeeds"></a>

**`centerNeeds`** · `src/frontend/components/ui/center.ts:9` · constant · ×5 files · ×5 uses

```ts
export const centerNeeds
```

What the chat in front needs: its top bar with the model name at its shortest. Measured by that bar, this until there is one.

<a id="interface-isResizing"></a>

**`isResizing`** · `src/frontend/components/ui/center.ts:77` · constant · ×5 files · ×12 uses

```ts
export const isResizing
```

While the user drags the edge of a sidebar or the seam between document and editor.

<a id="interface-rightPanel"></a>

**`rightPanel`** · `src/frontend/components/ui/center.ts:30-38` · constant · ×5 files · ×6 uses

```ts
export const rightPanel
```

The side panel of the tab in front, null before there is one.

<a id="interface-MIN_CONTENT_PX"></a>

**`MIN_CONTENT_PX`** · `src/frontend/components/ui/center.ts:11` · constant · ×4 files · ×4 uses

```ts
export const MIN_CONTENT_PX
```

Narrowest document or canvas in the left sidebar.

<a id="interface-BARLESS_CLASS"></a>

**`BARLESS_CLASS`** · `src/frontend/components/ui/center.ts:47` · constant · ×3 files · ×4 uses

```ts
export const BARLESS_CLASS
```

Hides a bar of such a view. Touch keeps it: it has no key to close the view with.

<a id="interface-SNAP_OUT_PX"></a>

**`SNAP_OUT_PX`** · `src/frontend/components/ui/center.ts:64` · constant · ×3 files · ×4 uses

```ts
export const SNAP_OUT_PX
```

Pointer travel that pulls it off again: longer, so that a snap holds against a trembling hand.

<a id="interface-centerYield"></a>

**`centerYield`** · `src/frontend/components/ui/center.ts:59` · constant · ×3 files · ×4 uses

```ts
export const centerYield
```

Runs when the user pushes the sidebar of this side over the center, in place of covering it. Null: the sidebar covers it.

<a id="interface-isSidebarBeside"></a>

**`isSidebarBeside`** · `src/frontend/components/ui/center.ts:41` · constant · ×3 files · ×4 uses

```ts
export const isSidebarBeside
```

The left sidebar lies open beside the center. A right panel dragged over the center then meets it, and both look like one card.

<a id="interface-leftCover"></a>

**`leftCover`** · `src/frontend/components/ui/center.ts:27` · constant · ×3 files · ×4 uses

```ts
export const leftCover
```

The left sidebar while it holds content, else null.

<a id="interface-MIN_PANEL_PX"></a>

**`MIN_PANEL_PX`** · `src/frontend/components/ui/center.ts:17` · constant · ×2 files · ×2 uses

```ts
export const MIN_PANEL_PX
```

Narrowest right panel beside the center.

<a id="interface-centerGrowth"></a>

**`centerGrowth`** · `src/frontend/components/ui/center.ts:44` · constant · ×2 files · ×4 uses

```ts
export const centerGrowth
```

How much wider the center gets until the left sidebar reaches the place it eases to: negative while that opens, 0 at rest.

<a id="interface-isGliding"></a>

**`isGliding`** · `src/frontend/components/ui/center.ts:74` · constant · ×2 files · ×3 uses

```ts
export const isGliding
```

While parts glide to new places the sidebars take their widths at once: easing too, they would move the places the parts head for.

<a id="interface-sidebarContentWidth"></a>

**`sidebarContentWidth`** · `src/frontend/components/ui/center.ts:13-15` · function · ×2 files · ×2 uses

```ts
export function sidebarContentWidth(sharedWidth: number, share: number, widest: number): number
```

Width of content in the left sidebar: `share` of both, within what fits beside the center.

<a id="interface-stretched"></a>

**`stretched`** · `src/frontend/components/ui/center.ts:69-71` · function · ×2 files · ×4 uses

```ts
export function stretched(pulledPx: number): number
```

How far the rubber band gives way to a pull: easily at first, then ever less.

<a id="interface-uncoverCenter"></a>

**`uncoverCenter`** · `src/frontend/components/ui/center.ts:50-56` · function · ×2 files · ×3 uses

```ts
export function uncoverCenter({ isCenteredKept = false } = {}): boolean
```

Bring the center back into view, with `isCenteredKept` not from under a centered tab. Tells whether it was covered.

<a id="interface-SNAP_IN_PX"></a>

**`SNAP_IN_PX`** · `src/frontend/components/ui/center.ts:62` · constant · ×1 files · ×1 uses

```ts
export const SNAP_IN_PX
```

Pointer travel past the center's narrowest width at which a sidebar snaps over it, while still held.
