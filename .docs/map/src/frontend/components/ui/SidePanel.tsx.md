# `src/frontend/components/ui/SidePanel.tsx`

The app's sidebar: a floating card at a window edge that eases open, can be dragged wider, and scrolls.

The navigation sidebar, the file panel and the document editor's edit chat use this card, so they share one shape and motion; the file lists beside diffs and architecture diagrams draw cards of their own. A diagram's details use the same card and turn it into a bottom sheet where there is no room beside the diagram. The scroll area replaces the native scrollbar with edge fades and a thin overlay thumb.

Consumes:
- The width and open state kept by the owner, for a sheet its height
- Pointer capture, which keeps a drag alive while the pointer crosses an embedded preview

Provides:
- A closed panel stays mounted but inert, so its state, scroll position and any embedded editor survive
- A switch between side card and bottom sheet keeps the content mounted
- A report once the closing animation ended, so an owner can stop costly content without it vanishing on screen
- The final width once per drag, not on every move
- A sheet pulled down far or fast enough asks its owner to close it, a shorter pull springs back
- The scrolling element itself, for owners that save and restore the scroll position
- The sidebar card look for other floating cards

Invariants:
- Scrolling must not re-render the content: fades and thumb are written to the DOM directly

Facts:
- Side card and sheet must both name height, width and gutter margin: motion leaves a style property that goes missing at its last value
- A sheet's grip lies over its top 44 px; what is to be pressed there needs a higher z-index
- The content keeps its open width while the card eases, so it slides instead of reflowing
- A drag cut short by unmounting is ended on cleanup, else the page would stay unselectable
- The drag's lower limit is fixed; the upper limit can be set by the owner

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/pointer.ts`](../../lib/pointer.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/diagram/DiagramDetails.tsx`](../diagram/DiagramDetails.tsx.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)
- [`src/frontend/components/ui/snap-view/magnet.ts`](snap-view/magnet.ts.md)
- [`src/frontend/features/editor/EditorSidebar.tsx`](../../features/editor/EditorSidebar.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/factory-panel/FactorySidebar.tsx`](../../features/factory-panel/FactorySidebar.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../features/factory/TaskTimeline.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](../../features/pi/BtwPanel.tsx.md)
- [`src/frontend/features/pi/useThreadFindings.tsx`](../../features/pi/useThreadFindings.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SidePanelScroll`](#interface-SidePanelScroll) | function | ×8 | ×16 | The vertical scroll area of a sidebar, without the native scrollbar. | `src/frontend/components/ui/SidePanel.tsx:205-284` |
| [`SidePanel`](#interface-SidePanel) | function | ×5 | ×10 | A sidebar card floating at the `side` edge of the window, the app's one sidebar shape. | `src/frontend/components/ui/SidePanel.tsx:134-185` |
| [`SIDEBAR_CARD_CLASS`](#interface-SIDEBAR_CARD_CLASS) | constant | ×2 | ×2 | Look of a sidebar card, shared by every floating card that should read as a sidebar (the picker's finder too): the… | `src/frontend/components/ui/SidePanel.tsx:33` |
| [`SIDE_CARD_INSET_PX`](#interface-SIDE_CARD_INSET_PX) | constant | ×1 | ×1 | Where an open card lies, as distances to the window's edges (`mt-3.5`, `mb-5` and the gutter below), for shapes that… | `src/frontend/components/ui/SidePanel.tsx:19` |
| [`PanelSheet`](#interface-PanelSheet) | interface | ×0 | ×0 | The panel as a bottom sheet of a flex column: `height` in px, `onDismiss` runs when its top edge was pulled down. | `src/frontend/components/ui/SidePanel.tsx:30` |
| [`SIDEBAR_LINE_CLASS`](#interface-SIDEBAR_LINE_CLASS) | constant | ×0 | ×0 | The thin line between a sidebar's sections. | `src/frontend/components/ui/SidePanel.tsx:194` |

<a id="interface-SidePanelScroll"></a>

**`SidePanelScroll`** · `src/frontend/components/ui/SidePanel.tsx:205-284` · function · ×8 files · ×16 uses

```tsx
export function SidePanelScroll({ className, hasTopLine = true, scrollerRef: outerScrollerRef, children }: {
  className?: string
  hasTopLine?: boolean
  scrollerRef?: Ref<HTMLDivElement>
  children: ReactNode
})
```

The vertical scroll area of a sidebar, without the native scrollbar.

- Content is cut at its edges: at the top by a thin line, unless `hasTopLine` is false (nothing above it in the card), at the bottom by
  the card or the line of the section below
- A thin overlay thumb shows while hovered or scrolling and can be dragged, it takes no width from the content
- `className` styles the scrolling element (padding, gaps)
- `scrollerRef` receives the scrolling element, e.g. to save and restore `scrollTop`

<a id="interface-SidePanel"></a>

**`SidePanel`** · `src/frontend/components/ui/SidePanel.tsx:134-185` · function · ×5 files · ×10 uses

```tsx
export function SidePanel({ side, open, width, onWidthChange, maxWidth = MAX_WIDTH, onShut, sheet, label, className, children, ref }: {
  side: Side
  open: boolean
  /** Open width in px. */
  width: number
  onWidthChange?: (width: number) => void
  maxWidth?: number
  /** Runs once the closing animation ended, when the content can no longer be seen. */
  onShut?: () => void
  /** Set: a bottom sheet instead of a side card, `side`, `width` and `onWidthChange` then do nothing. */
  sheet?: PanelSheet
  /** Accessible name of the panel landmark. */
  label?: string
  className?: string
  children: ReactNode
  ref?: Ref<HTMLElement>
})
```

A sidebar card floating at the `side` edge of the window, the app's one sidebar shape.

- Opens and closes by easing its width, the gutter to the edge and its opacity follow, the content slides with the edge
- Stays mounted while closed (state, scroll position and Neovim survive), then inert and hidden from assistive tech;
  `onShut` lets the owner stop costly content once it can no longer be seen
- `onWidthChange` makes the inner edge a drag handle between `MIN_WIDTH` and `maxWidth`, the owner keeps the width
- `sheet` lays it out as a bottom sheet as wide as its parent; it may come and go, the content stays mounted.
  Its top 44 px pull it down: what is to be pressed there needs `relative z-20`
- Scrolling content goes in a `SidePanelScroll`

<a id="interface-SIDEBAR_CARD_CLASS"></a>

**`SIDEBAR_CARD_CLASS`** · `src/frontend/components/ui/SidePanel.tsx:33` · constant · ×2 files · ×2 uses

```tsx
export const SIDEBAR_CARD_CLASS
```

Look of a sidebar card, shared by every floating card that should read as a sidebar (the picker's finder too): the cards' fill, the panel shadow.

<a id="interface-SIDE_CARD_INSET_PX"></a>

**`SIDE_CARD_INSET_PX`** · `src/frontend/components/ui/SidePanel.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const SIDE_CARD_INSET_PX
```

Where an open card lies, as distances to the window's edges (`mt-3.5`, `mb-5` and the gutter below), for shapes that preview one.

<a id="interface-PanelSheet"></a>

**`PanelSheet`** · `src/frontend/components/ui/SidePanel.tsx:30` · interface · ×0 files · ×0 uses

```tsx
export interface PanelSheet
```

The panel as a bottom sheet of a flex column: `height` in px, `onDismiss` runs when its top edge was pulled down.

<a id="interface-SIDEBAR_LINE_CLASS"></a>

**`SIDEBAR_LINE_CLASS`** · `src/frontend/components/ui/SidePanel.tsx:194` · constant · ×0 files · ×0 uses

```tsx
export const SIDEBAR_LINE_CLASS
```

The thin line between a sidebar's sections.
