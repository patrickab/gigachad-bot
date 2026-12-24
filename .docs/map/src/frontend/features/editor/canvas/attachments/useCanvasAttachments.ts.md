# `src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`

Manages frames and attachment windows once they are on the canvas: size ratio, title, fullscreen, removal.

Consumes:
- The canvas history's two write paths, with and without an undo step
- The project's document rename, for windows whose title is the file's name

Provides:
- Windows follow a file renamed in the add menu and disappear when its delete becomes final
- Edits of an inline nested canvas are stored in the parent document through the same patch path

Invariants:
- Patches such as PDF page, title, connection style and nested edits write no undo step; removal by the user does
- A patch that changes nothing must not write, or viewers reporting their state would cause needless saves

State:
- Measured aspect ratios and the fullscreen window live in component state, not in the document

Facts:
- A nested canvas has its own undo history, which is why its edits bypass the parent's
- Retitling renames the file itself for kinds marked so; if that fails, the stored name stays
- Pages always use the A4 ratio, images and PDFs a fallback until measured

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
