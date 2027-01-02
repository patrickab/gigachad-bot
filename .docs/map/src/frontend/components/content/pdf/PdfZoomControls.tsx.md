# `src/frontend/components/content/pdf/PdfZoomControls.tsx`

The PDF viewer's floating buttons: zoom out, zoom presets, zoom in, and light or dark paper.

Consumes:
- The viewer's zoom state, including its largest zoom, and its light-paper setting
- The shared action menu for the presets

Provides:
- With a mouse, controls that appear only while the pointer is near them or the preset menu is open
- On a device without hover, controls that always show; for a coarse pointer the buttons are enlarged

Facts:
- The paper toggle flushes the state synchronously inside the app's theme color transition
- Nearness follows `mousemove` over the viewer's root element
- The current preset is a checked menu radio row marked by its colour alone, without the menu's check mark

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/pdf/usePdfZoom.ts`](usePdfZoom.ts.md)
- [`src/frontend/components/ui/ActionMenu.tsx`](../../ui/ActionMenu.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/themeTransition.ts`](../../../lib/themeTransition.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfZoomControls`](#interface-PdfZoomControls) | function | ×1 | ×1 | Controls in the page's top-right corner. With a mouse they show while it is near them over `hostRef`, or while the zoom… | `src/frontend/components/content/pdf/PdfZoomControls.tsx:19-93` |

<a id="interface-PdfZoomControls"></a>

**`PdfZoomControls`** · `src/frontend/components/content/pdf/PdfZoomControls.tsx:19-93` · function · ×1 files · ×1 uses

```tsx
export function PdfZoomControls({ hostRef, zoom, topInset, pageRightGap, lightPaper, setLightPaper }: {
  hostRef: RefObject<HTMLElement | null>
  zoom: PdfZoom
  topInset: number
  /** Px between the page's right edge and the viewer's. */
  pageRightGap: number
  lightPaper: boolean
  setLightPaper: Dispatch<SetStateAction<boolean>>
})
```

Controls in the page's top-right corner. With a mouse they show while it is near them over `hostRef`, or while the zoom menu is open.
