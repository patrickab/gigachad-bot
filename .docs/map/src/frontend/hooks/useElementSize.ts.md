# `src/frontend/hooks/useElementSize.ts`

React hook that measures an element's rendered size and follows its resizes without a stale frame

Provides:
- The size is measured before the first paint and rounded to whole pixels, with unchanged sizes causing no render
- With `keepsWhileHidden`, a size of 0 by 0 is ignored, so an element taken out of layout (e.g. with its tab) keeps its last size and neither hiding nor showing it renders

Facts:
- Resizes commit synchronously inside the observer callback on purpose: a normal render would show layouts derived from the size one frame late
- The first measurement includes padding and border, later ones report the content box only, so they differ on an element that has either
- With a ref object the element is read when the effect runs; an element that mounts later needs a callback ref kept in state

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/components/diagram/DiagramCard.tsx`](../components/diagram/DiagramCard.tsx.md)
- [`src/frontend/components/diagram/DiagramDetails.tsx`](../components/diagram/DiagramDetails.tsx.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/features/conversation/ComposerDock.tsx`](../features/conversation/ComposerDock.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](../features/latex/present/SlideView.tsx.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](../features/mobile/files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](../features/mobile/files/PdfFileView.tsx.md)
- [`src/frontend/features/pi/BrowserPanel.tsx`](../features/pi/BrowserPanel.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../features/pi/session-page/SessionOverview.tsx.md)
- [`src/frontend/features/settings/NetworkMap.tsx`](../features/settings/NetworkMap.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../features/workbench/WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useElementSize`](#interface-useElementSize) | function | ×14 | ×15 | Rounded size of an element, `initial` until it is measured; a render with the new size shows in the same frame as the… | `src/frontend/hooks/useElementSize.ts:15-35` |

<a id="interface-useElementSize"></a>

**`useElementSize`** · `src/frontend/hooks/useElementSize.ts:15-35` · function · ×14 files · ×15 uses

```ts
export function useElementSize(ref: RefObject<HTMLElement | null> | HTMLElement | null, initial: Size = ZERO_SIZE, { keepsWhileHidden = false } = {}): Size
```

Rounded size of an element, `initial` until it is measured; a render with the new size shows in the same frame as the resize.
`keepsWhileHidden`: an element taken out of layout, e.g. with its tab, keeps its last size, so neither hiding nor showing it renders.
