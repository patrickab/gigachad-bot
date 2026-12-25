# `src/frontend/features/editor/canvas/CanvasTextNote.tsx`

A text note on the canvas: rendered Markdown that turns into its source text while edited.

Consumes:
- The canvas's zoom and pan, because the note is HTML positioned over the canvas SVG
- Which note is being edited, decided by the canvas's text note hook

Provides:
- Clicking the rendered note asks to edit it; clicking a link inside follows the link instead
- Move and resize grips that hand the drag to the canvas

Invariants:
- While focused, the textarea owns Escape, so leaving a note does not close an enclosing overlay
- Key presses in the textarea must not bubble: the canvas's window-level undo keys and Space handling do not skip text fields

Facts:
- Enter without the modifier key ends editing instead of inserting a line break
- Canvas exports draw the note's source text, not its rendered Markdown

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasResizeHandle.tsx`](CanvasResizeHandle.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](selection/useCanvasDrag.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasTextNote`](#interface-CanvasTextNote) | function | ×1 | ×1 | A text note: Markdown while unfocused, a source textarea once clicked. Rasterized as source text in canvas exports. | `src/frontend/features/editor/canvas/CanvasTextNote.tsx:65-93` |

<a id="interface-CanvasTextNote"></a>

**`CanvasTextNote`** · `src/frontend/features/editor/canvas/CanvasTextNote.tsx:65-93` · function · ×1 files · ×1 uses

```tsx
export function CanvasTextNote({ note: t, scale, offset, editing, autoFocus, onStartEditing, onEdit, onFocusNote, onBlurNote, onDragStart }: CanvasTextNoteProps)
```

A text note: Markdown while unfocused, a source textarea once clicked. Rasterized as source text in canvas exports.
