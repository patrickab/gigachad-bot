# `src/frontend/features/editor/canvas/CanvasTextNote.tsx`

A text note on the desktop canvas: rendered Markdown, a source textarea while edited, with move and resize handles.

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasResizeHandle.tsx`](CanvasResizeHandle.tsx.md)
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
| [`CanvasTextNote`](#interface-CanvasTextNote) | function | ×1 | ×1 | A text note: Markdown while unfocused, a source textarea once clicked. Rasterized as source text in canvas exports. | `src/frontend/features/editor/canvas/CanvasTextNote.tsx:64-92` |

<a id="interface-CanvasTextNote"></a>

**`CanvasTextNote`** · `src/frontend/features/editor/canvas/CanvasTextNote.tsx:64-92` · function · ×1 files · ×1 uses

```tsx
export function CanvasTextNote({ note: t, scale, offset, editing, autoFocus, onStartEditing, onEdit, onFocusNote, onBlurNote, onDragStart }: CanvasTextNoteProps)
```

A text note: Markdown while unfocused, a source textarea once clicked. Rasterized as source text in canvas exports.
