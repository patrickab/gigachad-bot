# `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`

Everything that puts new content on a canvas: pages, image frames, attachment windows and pasted images.

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](../../../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](../../../../lib/domain/canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasInsert`](#interface-useCanvasInsert) | function | ×1 | ×1 | Everything that puts new content on a canvas: pages, image frames, attachment windows and pasted images. | `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts:28-111` |

<a id="interface-useCanvasInsert"></a>

**`useCanvasInsert`** · `src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts:28-111` · function · ×1 files · ×1 uses

```ts
export function useCanvasInsert({ liveRef, commit, pointAtCenter, slug, depth, active }: CanvasInsertOptions)
```

Everything that puts new content on a canvas: pages, image frames, attachment windows and pasted images.
