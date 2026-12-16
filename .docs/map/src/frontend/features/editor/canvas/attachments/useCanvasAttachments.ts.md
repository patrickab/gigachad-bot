# `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`

?

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/contexts/ProjectContext.tsx`](../../../../contexts/ProjectContext.tsx.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](../../../../lib/domain/canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasAttachments`](#interface-useCanvasAttachments) | function | ×1 | ×1 | Frames and attachment windows once placed: measured aspects, removal, fullscreen, patches, retitles and the add menu's… | `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts:16-87` |

<a id="interface-useCanvasAttachments"></a>

**`useCanvasAttachments`** · `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts:16-87` · function · ×1 files · ×1 uses

```ts
export function useCanvasAttachments({ liveRef, commit, applyChange, slug }: CanvasAttachmentsOptions)
```

Frames and attachment windows once placed: measured aspects, removal, fullscreen, patches, retitles and the add menu's file renames and deletes.
