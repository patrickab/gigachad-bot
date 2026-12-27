# `src/frontend/components/diagram/PictureFrame.tsx`

Frames a drawn mermaid diagram or mind map so it can be panned, zoomed, copied and saved.

Consumes:
- The drawn picture and its bounds from chat-ui
- The shared camera gestures, the host's scale and the visual copy and save buttons

Provides:
- A picture never wider than its text, fitted when large, that takes the wheel after a click until Escape or a press outside

Invariants:
- The pointer is captured only once a press becomes a drag, or the map's fold points and links would lose their click

Facts:
- A host gives the diagram its whole space by setting the CSS variable `--diagram-height`, which the frame reads from its computed style
- A picture the user moved or folded keeps its camera when redrawn

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/content/VisualActions.tsx`](../content/VisualActions.tsx.md)
- [`src/frontend/components/content/visualFiles.ts`](../content/visualFiles.ts.md)
- [`src/frontend/components/diagram/PictureFrame.css`](PictureFrame.css.md)
- [`src/frontend/contexts/HostScaleContext.ts`](../../contexts/HostScaleContext.ts.md)
- [`src/frontend/hooks/useCameraGestures.ts`](../../hooks/useCameraGestures.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../hooks/useViewportReframe.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../content/markdown/MarkdownRenderer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PictureFrame`](#interface-PictureFrame) | function | ×1 | ×2 |  | `src/frontend/components/diagram/PictureFrame.tsx:59-259` |

<a id="interface-PictureFrame"></a>

**`PictureFrame`** · `src/frontend/components/diagram/PictureFrame.tsx:59-259` · function · ×1 files · ×2 uses

```tsx
export function PictureFrame({ source, bounds, children }: DiagramFrameProps)
```
