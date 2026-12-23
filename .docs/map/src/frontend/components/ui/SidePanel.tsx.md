# `src/frontend/components/ui/SidePanel.tsx`

Sidebar primitives: the floating SidePanel card with an eased, draggable width, and the scrollbar-less SidePanelScroll.

Holds two hand-written pointer-capture drags: the card's inner-edge resize handle (useSidePanel-style hook, `handlePointerDown`) and the scroll thumb (`onThumbPointerDown`). Both capture the pointer on the element and listen on it for pointermove and lostpointercapture.

Consumes:
- lib/utils cn
- framer-motion

Provides:
- SidePanel, SidePanelScroll, SIDEBAR_CARD_CLASS

Invariants:
- A resize drag cut short by unmount must reset body cursor and user-select (stopDrag ref cleanup)
- The resize drag ends on lostpointercapture, which covers release and cancel alike

Facts:
- The resize handle logic is duplicated almost line for line in features/factory/FactoryBoard.tsx ColumnGap; features/workbench/WorkbenchSplit.tsx PageResizeHandles is a third, simpler copy
- lib/pointer.ts trackPointer is not used here

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)
- [`src/frontend/features/editor/EditorSidebar.tsx`](../../features/editor/EditorSidebar.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/factory/TaskDiff.tsx`](../../features/factory/TaskDiff.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../features/factory/TaskTimeline.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](../../features/pi/BtwPanel.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../../features/pi/FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SidePanelScroll`](#interface-SidePanelScroll) | function | ×5 | ×10 | The vertical scroll area of a sidebar, without the native scrollbar. | `src/frontend/components/ui/SidePanel.tsx:154-238` |
| [`SidePanel`](#interface-SidePanel) | function | ×3 | ×6 | A sidebar card floating at the `side` edge of the window, the app's one sidebar shape. | `src/frontend/components/ui/SidePanel.tsx:93-133` |
| [`SIDEBAR_CARD_CLASS`](#interface-SIDEBAR_CARD_CLASS) | constant | ×2 | ×2 | Look of a sidebar card, shared by every floating card that should read as a sidebar (the picker's finder too): the… | `src/frontend/components/ui/SidePanel.tsx:21` |

<a id="interface-SidePanelScroll"></a>

**`SidePanelScroll`** · `src/frontend/components/ui/SidePanel.tsx:154-238` · function · ×5 files · ×10 uses

```tsx
export function SidePanelScroll({ className, scrollerRef: outerScrollerRef, children }: {
  className?: string
  scrollerRef?: Ref<HTMLDivElement>
  children: ReactNode
})
```

The vertical scroll area of a sidebar, without the native scrollbar.

- Content clipped at an edge fades out there, deeper the more is clipped, up to `EDGE_FADE_PX`
- A thin overlay thumb shows while hovered or scrolling and can be dragged, it takes no width from the content
- `className` styles the scrolling element (padding, gaps)
- `scrollerRef` receives the scrolling element, e.g. to save and restore `scrollTop`

<a id="interface-SidePanel"></a>

**`SidePanel`** · `src/frontend/components/ui/SidePanel.tsx:93-133` · function · ×3 files · ×6 uses

```tsx
export function SidePanel({ side, open, width, onWidthChange, maxWidth = MAX_WIDTH, label, className, children, ref }: {
  side: Side
  open: boolean
  /** Open width in px. */
  width: number
  onWidthChange?: (width: number) => void
  maxWidth?: number
  /** Accessible name of the panel landmark. */
  label?: string
  className?: string
  children: ReactNode
  ref?: Ref<HTMLElement>
})
```

A sidebar card floating at the `side` edge of the window, the app's one sidebar shape.

- Opens and closes by easing its width, the gutter to the edge and its opacity follow, the content slides with the edge
- Stays mounted while closed (state, scroll position and Neovim survive), then inert and hidden from assistive tech
- `onWidthChange` makes the inner edge a drag handle between `MIN_WIDTH` and `maxWidth`, the owner keeps the width
- Scrolling content goes in a `SidePanelScroll`

<a id="interface-SIDEBAR_CARD_CLASS"></a>

**`SIDEBAR_CARD_CLASS`** · `src/frontend/components/ui/SidePanel.tsx:21` · constant · ×2 files · ×2 uses

```tsx
export const SIDEBAR_CARD_CLASS
```

Look of a sidebar card, shared by every floating card that should read as a sidebar (the picker's finder too): the cards' fill, the panel shadow.
