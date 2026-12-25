# `src/frontend/features/editor/canvas/CompanionCanvas.tsx`

?

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/top-bar/TopBar.tsx`](../../../components/ui/top-bar/TopBar.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CompanionCanvas`](#interface-CompanionCanvas) | constant | ×0 | ×0 | A stored canvas beside the tab's surface, in a window or a side panel. Its host puts it in a `KeyScope`, together with… | `src/frontend/features/editor/canvas/CompanionCanvas.tsx:43-57` |
| [`companionScale`](#interface-companionScale) | function | ×0 | ×0 | The scale a canvas `width` px wide is shown at. | `src/frontend/features/editor/canvas/CompanionCanvas.tsx:17-19` |

<a id="interface-CompanionCanvas"></a>

**`CompanionCanvas`** · `src/frontend/features/editor/canvas/CompanionCanvas.tsx:43-57` · constant · ×0 files · ×0 uses

```tsx
export const CompanionCanvas
```

A stored canvas beside the tab's surface, in a window or a side panel. Its host puts it in a `KeyScope`, together with the strip.

- Its tools float over the drawing in the pills of a canvas tab's top bar, the pens in the middle
- Tools and drawing shrink together with its width. Only the tools by CSS: the drawing takes the scale as its host's zoom, so the pen stays exact
- The pills make room while one of its attachments fills the canvas, whose title bar would lie under them

<a id="interface-companionScale"></a>

**`companionScale`** · `src/frontend/features/editor/canvas/CompanionCanvas.tsx:17-19` · function · ×0 files · ×0 uses

```tsx
export function companionScale(width: number): number
```

The scale a canvas `width` px wide is shown at.
