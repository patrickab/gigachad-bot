# `src/frontend/components/ui/SidePanel.tsx`

The app's sidebar: a floating card at a window edge that eases open, can be dragged wider, and scrolls.

The navigation sidebar, the file panel and other side cards use this, so they share one shape and motion. A diagram's details turn it into a bottom sheet where there is no room beside the diagram. Its scroll area replaces the native scrollbar with a top line and a thin overlay thumb.

Consumes:
- The width and open state kept by the owner, for a sheet its height
- Pointer capture, which keeps a drag alive over embedded previews
- The shared center stores: whether an edge is being dragged or the app glides, and the announcement of how the center will grow

Provides:
- A closed panel stays mounted but inert, so its state and scroll position survive
- A switch between side card and bottom sheet keeps the content mounted
- A report once the closing animation ended, and one once the card arrived at its open place, also after a change of its width
- The final width once per drag; with a widest width, a pull past it stretches and then reports a greater width, for the owner to decide what that does
- For a card that takes its room from the center (`movesCenter`), how much wider the center gets until the card reaches the place it eases to
- A sheet pulled down far or fast enough asks its owner to close it
- The scrolling element itself, for owners that save the scroll position
- The sidebar card look for other floating cards

Invariants:
- Scrolling must not re-render the content: the thumb is written to the DOM directly
- The announced center growth is computed like the card's own gutters and overlap; it is 0 while an edge is dragged and once such a card is unmounted or no longer moves the center

Facts:
- Opening and closing ease over 0.2 s, or 0.34 s for a card that slides over the center; instantly under reduced motion and while an edge is dragged or the app glides
- Side card and sheet must both name height, width and gutter margin: motion leaves a missing property at its last value
- A sheet's grip lies over its top 44 px; what is pressed there needs a higher z-index
- The content keeps its open width while the card eases
- A drag cut short by unmounting is ended on cleanup

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/center.ts`](center.ts.md)
- [`src/frontend/lib/pointer.ts`](../../lib/pointer.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)
- [`src/frontend/components/diagram/DiagramDetails.tsx`](../diagram/DiagramDetails.tsx.md)
- [`src/frontend/components/ui/CenterCard.tsx`](CenterCard.tsx.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](Library.tsx.md)
- [`src/frontend/components/ui/snap-view/magnet.ts`](snap-view/magnet.ts.md)
- [`src/frontend/features/editor/EditorSidebar.tsx`](../../features/editor/EditorSidebar.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../features/factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](../../features/pi/BtwPanel.tsx.md)
- [`src/frontend/features/workbench/JoinedHalves.tsx`](../../features/workbench/JoinedHalves.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../../features/workbench/WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/arrangement.ts`](../../features/workbench/arrangement.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SidePanelScroll`](#interface-SidePanelScroll) | function | ×9 | ×18 | The vertical scroll area of a sidebar; its thumb shows while hovered or scrolling and takes no width. `className`… | `src/frontend/components/ui/SidePanel.tsx:273-352` |
| [`SidePanel`](#interface-SidePanel) | function | ×6 | ×12 | A sidebar card at the `side` edge of the window, or a sheet at the bottom of its column. Scrolling content goes in a… | `src/frontend/components/ui/SidePanel.tsx:218-263` |
| [`SIDEBAR_CARD_CLASS`](#interface-SIDEBAR_CARD_CLASS) | constant | ×5 | ×5 | Look of a sidebar card, for every floating card that should read as one. | `src/frontend/components/ui/SidePanel.tsx:84` |
| [`SIDE_CARD_INSET_PX`](#interface-SIDE_CARD_INSET_PX) | constant | ×5 | ×9 | Distances of an open card to the window's edges: `mt-3.5`, `mb-5` and the gutter. | `src/frontend/components/ui/SidePanel.tsx:15` |
| [`SIDEBAR_LINE_CLASS`](#interface-SIDEBAR_LINE_CLASS) | constant | ×0 | ×0 |  | `src/frontend/components/ui/SidePanel.tsx:270` |

<a id="interface-SidePanelScroll"></a>

**`SidePanelScroll`** · `src/frontend/components/ui/SidePanel.tsx:273-352` · function · ×9 files · ×18 uses

```tsx
export function SidePanelScroll({ className, hasTopLine = true, scrollerRef: outerScrollerRef, children }: {
  className?: string
  /** Off where nothing lies above the content in the card. */
  hasTopLine?: boolean
  scrollerRef?: Ref<HTMLDivElement>
  children: ReactNode
})
```

The vertical scroll area of a sidebar; its thumb shows while hovered or scrolling and takes no width. `className` styles the scrolling element.

<a id="interface-SidePanel"></a>

**`SidePanel`** · `src/frontend/components/ui/SidePanel.tsx:218-263` · function · ×6 files · ×12 uses

```tsx
export function SidePanel({ open, onShut, onArrived, label, className, children, ref, ...placement }: SidePanelProps)
```

A sidebar card at the `side` edge of the window, or a sheet at the bottom of its column. Scrolling content goes in a `SidePanelScroll`.

The content stays mounted while the panel is closed, then inert, and when `side` changes.

<a id="interface-SIDEBAR_CARD_CLASS"></a>

**`SIDEBAR_CARD_CLASS`** · `src/frontend/components/ui/SidePanel.tsx:84` · constant · ×5 files · ×5 uses

```tsx
export const SIDEBAR_CARD_CLASS
```

Look of a sidebar card, for every floating card that should read as one.

<a id="interface-SIDE_CARD_INSET_PX"></a>

**`SIDE_CARD_INSET_PX`** · `src/frontend/components/ui/SidePanel.tsx:15` · constant · ×5 files · ×9 uses

```tsx
export const SIDE_CARD_INSET_PX
```

Distances of an open card to the window's edges: `mt-3.5`, `mb-5` and the gutter.

<a id="interface-SIDEBAR_LINE_CLASS"></a>

**`SIDEBAR_LINE_CLASS`** · `src/frontend/components/ui/SidePanel.tsx:270` · constant · ×0 files · ×0 uses

```tsx
export const SIDEBAR_LINE_CLASS
```
