# `src/frontend/features/editor/canvas/CompanionCanvas.tsx`

Shows a stored drawing canvas in a window or side panel beside the tab's main content.

Consumes:
- The collaborative canvas editor for the canvas's path, which also tells when one of the canvas's windows fills it
- Top bar slots of its own, since the tab's top bar belongs to the content underneath

Provides:
- A canvas narrower than 900 px is shown scaled down, to no less than half, with tools floating over the drawing

Invariants:
- The host puts it in a `KeyScope`

Facts:
- The scale reaches the editor as its host's zoom and not by CSS, so the pen stays exact
- The tools hide while an attachment fills the canvas, whose title bar would lie under them
- That is kept in state and not selected with `:has()`, which would restyle the whole canvas for every node inserted into it
- The tools start a little below the top edge, else the ledge's grip takes their presses
- A hidden element keeps its last scale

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
| [`CompanionCanvas`](#interface-CompanionCanvas) | constant | ×0 | ×0 | Its host puts it in a `KeyScope`. Its tools float over the drawing. | `src/frontend/features/editor/canvas/CompanionCanvas.tsx:37-55` |
| [`companionScale`](#interface-companionScale) | function | ×0 | ×0 |  | `src/frontend/features/editor/canvas/CompanionCanvas.tsx:18-20` |

<a id="interface-CompanionCanvas"></a>

**`CompanionCanvas`** · `src/frontend/features/editor/canvas/CompanionCanvas.tsx:37-55` · constant · ×0 files · ×0 uses

```tsx
export const CompanionCanvas
```

Its host puts it in a `KeyScope`. Its tools float over the drawing.

<a id="interface-companionScale"></a>

**`companionScale`** · `src/frontend/features/editor/canvas/CompanionCanvas.tsx:18-20` · function · ×0 files · ×0 uses

```tsx
export function companionScale(width: number): number
```
