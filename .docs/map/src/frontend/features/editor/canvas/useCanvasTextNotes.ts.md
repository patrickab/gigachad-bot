# `src/frontend/features/editor/canvas/useCanvasTextNotes.ts`

?

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasTextNotes`](#interface-useCanvasTextNotes) | function | ×1 | ×1 | Text notes: typing on the bare canvas starts one at the pointer. Notes render as Markdown when unfocused; Enter… | `src/frontend/features/editor/canvas/useCanvasTextNotes.ts:23-89` |

<a id="interface-useCanvasTextNotes"></a>

**`useCanvasTextNotes`** · `src/frontend/features/editor/canvas/useCanvasTextNotes.ts:23-89` · function · ×1 files · ×1 uses

```ts
export function useCanvasTextNotes({ liveRef, snapshot, applyChange, endGesture, penColor, pointAtCenter }: CanvasTextNotesOptions)
```

Text notes: typing on the bare canvas starts one at the pointer. Notes render as Markdown when
unfocused; Enter switches from source to formatted content, clicking the rendered note reopens its textarea.
