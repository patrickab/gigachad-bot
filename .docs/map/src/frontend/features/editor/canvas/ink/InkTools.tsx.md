# `src/frontend/features/editor/canvas/ink/InkTools.tsx`

Pen, highlighter and eraser controls, with colour and width, for the drawing canvas and PDF viewer.

Consumes:
- The ink colours and stroke widths of the canvas

Provides:
- The ink settings, where `color` and `width` are what a new stroke gets
- Pen and highlighter keep their own colour and share the size
- Choosing the active tool again turns it off

State:
- Tool, size and colours in React state of the caller; recent colours in the picker

Facts:
- A press in the browser's native colour picker counts as outside, so the popover stays open while that input has focus

## Directory

- [`src/frontend/features/editor/canvas/ink/`](../ink.md)

## Imports

- [`src/frontend/components/ui/ToolbarButtons.tsx`](../../../../components/ui/ToolbarButtons.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](canvasInk.ts.md)
- [`src/frontend/hooks/useOutsidePress.ts`](../../../../hooks/useOutsidePress.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../../lib/drawing.ts.md)
- [`src/frontend/lib/utils.ts`](../../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](useInkSurface.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../pdf/AnnotatedPdfViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InkSettings`](#interface-InkSettings) | interface | ×2 | ×2 | `color` and `width` are what a new stroke gets. | `src/frontend/features/editor/canvas/ink/InkTools.tsx:80-92` |
| [`useInkSettings`](#interface-useInkSettings) | function | ×2 | ×2 | Pen and highlighter keep their own colour, the size applies to both. | `src/frontend/features/editor/canvas/ink/InkTools.tsx:95-110` |
| [`InkTools`](#interface-InkTools) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/InkTools.tsx:126-136` |
| [`StrokeControls`](#interface-StrokeControls) | function | ×1 | ×1 | Width and colour of the next stroke. | `src/frontend/features/editor/canvas/ink/InkTools.tsx:113-124` |

<a id="interface-InkSettings"></a>

**`InkSettings`** · `src/frontend/features/editor/canvas/ink/InkTools.tsx:80-92` · interface · ×2 files · ×2 uses

```tsx
export interface InkSettings
```

`color` and `width` are what a new stroke gets.

<a id="interface-useInkSettings"></a>

**`useInkSettings`** · `src/frontend/features/editor/canvas/ink/InkTools.tsx:95-110` · function · ×2 files · ×2 uses

```tsx
export function useInkSettings(): InkSettings
```

Pen and highlighter keep their own colour, the size applies to both.

<a id="interface-InkTools"></a>

**`InkTools`** · `src/frontend/features/editor/canvas/ink/InkTools.tsx:126-136` · function · ×1 files · ×1 uses

```tsx
export function InkTools({ ink }: { ink: InkSettings })
```

<a id="interface-StrokeControls"></a>

**`StrokeControls`** · `src/frontend/features/editor/canvas/ink/InkTools.tsx:113-124` · function · ×1 files · ×1 uses

```tsx
export function StrokeControls({ ink }: { ink: InkSettings })
```

Width and colour of the next stroke.
