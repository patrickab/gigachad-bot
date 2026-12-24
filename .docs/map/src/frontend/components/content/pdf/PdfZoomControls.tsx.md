# `src/frontend/components/content/pdf/PdfZoomControls.tsx`

The PDF viewer's floating buttons: zoom out, zoom presets, zoom in, and light or dark paper.

Consumes:
- The viewer's zoom state and its light-paper setting

Provides:
- Controls that appear only while the pointer is near them or the preset menu is open

Facts:
- The paper toggle flushes the state synchronously inside the app's theme color transition
- The buttons follow pointer movement over the viewer's root element, so without a pointer that moves there they appear only when the keyboard opens the preset menu

## Directory

- [`src/frontend/components/content/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/pdf/usePdfZoom.ts`](usePdfZoom.ts.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../ui/MenuPopover.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/themeTransition.ts`](../../../lib/themeTransition.ts.md)

## Imported by

- [`src/frontend/components/content/PdfViewer.tsx`](../PdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfZoomControls`](#interface-PdfZoomControls) | function | ×1 | ×1 | Zoom out / preset menu / zoom in, plus the light-paper toggle, CONTROLS_PADDING px inside the page's top-right corner. | `src/frontend/components/content/pdf/PdfZoomControls.tsx:21-107` |

<a id="interface-PdfZoomControls"></a>

**`PdfZoomControls`** · `src/frontend/components/content/pdf/PdfZoomControls.tsx:21-107` · function · ×1 files · ×1 uses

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

Zoom out / preset menu / zoom in, plus the light-paper toggle, CONTROLS_PADDING px inside the page's top-right corner.

- Shows while the pointer moves within CONTROLS_VICINITY px of it over `hostRef`, or while the zoom menu is open
