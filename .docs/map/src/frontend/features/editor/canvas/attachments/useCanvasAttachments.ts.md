# `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`

Manages frames and attachment windows once they are on the canvas: size ratio, title, fullscreen, removal, their files.

Consumes:
- The canvas history's write paths: an undo step, a write inside the gesture, and an outside change
- The project's document rename, for windows whose title is the file's name
- The shared file move and removal announcements, from this device and others

Provides:
- Attachment windows and image frames follow renamed files and disappear with removed files or folders
- Windows of a file deleted in the add menu disappear, also when it was only unlinked
- Edits of an inline nested canvas are stored in the parent document through the same patch path

Invariants:
- Patches such as PDF page, title, connection style and nested edits write no undo step; removal by the user does
- Following a file is no undo step
- A patch that changes nothing must not write, or viewers reporting their state would cause needless saves
- A guest subscribes to no file announcements, since that opens the owner's change feed

State:
- Measured aspect ratios and the fullscreen window live in component state, not in the document

Facts:
- A file deleted in the sidebar or on another device but still held by a canvas is not removed, so its window stays
- A nested canvas has its own undo history, which is why its edits bypass the parent's
- Retitling renames the file itself for kinds marked so; if that fails, the stored name stays
- Pages always use the A4 ratio, images and PDFs a fallback until measured

## Directory

- [`src/frontend/features/editor/canvas/attachments/`](../attachments.md)

## Imports

- [`src/frontend/contexts/ProjectContext.tsx`](../../../../contexts/ProjectContext.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](../../../../lib/domain/canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/paths.ts`](../../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasAttachments`](#interface-useCanvasAttachments) | function | ×1 | ×1 | Frames and attachment windows once placed: measured aspects, removal, fullscreen, patches, retitles and following their… | `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts:36-119` |

<a id="interface-useCanvasAttachments"></a>

**`useCanvasAttachments`** · `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts:36-119` · function · ×1 files · ×1 uses

```ts
export function useCanvasAttachments({ liveRef, commit, applyChange, applyOutsideChange, slug, isGuest }: CanvasAttachmentsOptions)
```

Frames and attachment windows once placed: measured aspects, removal, fullscreen, patches, retitles and following their files and the add menu's deletes.
