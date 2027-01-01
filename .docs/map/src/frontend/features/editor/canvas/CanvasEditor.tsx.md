# `src/frontend/features/editor/canvas/CanvasEditor.tsx`

The infinite pan and zoom canvas itself: assembles ink, frames, attachment windows, text notes and toolbar.

Every place that shows an editable desktop canvas mounts this file's editor: scratch, stored, file-based, shared and nested canvases. The plain editor holds no document of its own: it wires the hooks for camera, history, ink, selection and attachments together and reports each edit to its owner. A second variant binds it to a live collaboration and tells the user when edits are not stored.

Consumes:
- A canvas document and a change callback from its owner, which does the persisting
- The status and retry of the canvas's collaboration, for the bound variant
- The zoom of the canvas embedding it, so nested content magnifies with its window
- Whether its tab is frontmost, which gates the window-level key and paste listeners
- Whether the user is a share link's guest, whose canvas follows no file changes

Provides:
- One editing surface for every way a canvas is stored; nesting depth and a missing project change what it offers
- Nested canvas windows: inline contents edit through the parent document, a referenced file opens its own collaboration
- A collaboration-bound editor for full-screen database canvases, file-backed windows and share links, with a line and Retry while the sync status is error or offline
- The one failed action of the canvas shown where it was taken: in the open add menu, at its window, or else on the canvas

Invariants:
- Camera state is local; every document edit goes through the change callback
- The body of a nested canvas is passed down to the attachment window as a function: importing the editor there would create an import cycle
- Frames and strokes share one transformed SVG group, so ink always lies over frame content
- File-backed canvas windows stop opening at nesting depth 2, otherwise two canvases embedding each other would recurse forever
- Undo, redo and typing belong to the innermost canvas around the event target, found by the `data-canvas-editor` attribute on each editor's root; undo and redo pressed outside every canvas go to the canvas at depth 0
- The guest flag must reach every nested canvas: a guest's page must not open the owner's change feed

Facts:
- The line for unsaved edits lives only in the bound variant, so every view of a collaboration shows the same one
- The line's wrapper is rendered also without the line, so the editor is not remounted when the status changes
- The line's text must hold after a permanent refusal (revoked link, deleted canvas), where nothing retries by itself
- The canvas's failure line takes the pointer only on its dismiss button and is invisible while ink is drawn or erased or a rubber band is dragged
- The add menu's open state is held here, so a failure of a closed menu shows on the canvas
- Undo and redo drop the stroke selection, because a restore can bring back or remove strokes under the highlight
- The empty document for a nested canvas without contents must stay one shared constant: a fresh one per render would reset the nested editor's identity
- Attachments get their own top bar scope, so nested canvases, diagrams and PDFs do not put controls into the bar this canvas uses
- Attachment windows and text notes are HTML positioned over the SVG and get zoom and pan as props
- The shown zoom percentage is relative to the host canvas's zoom

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/diagram/DiagramShapes.tsx`](../../../components/diagram/DiagramShapes.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolMenu.tsx`](CanvasToolMenu.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAddMenu.tsx`](attachments/CanvasAddMenu.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](attachments/CanvasFrameView.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`](attachments/canvasTransfer.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`](attachments/useCanvasInsert.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx`](camera/CanvasDotGrid.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx`](camera/CanvasMinimap.tsx.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](camera/useCanvasCamera.ts.md)
- [`src/frontend/features/editor/canvas/canvas.css`](canvas.css.md)
- [`src/frontend/features/editor/canvas/canvasFailures.tsx`](canvasFailures.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramControls.tsx`](diagram/DiagramControls.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx`](diagram/DiagramLayer.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](diagram/useDiagram.ts.md)
- [`src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx`](ink/CanvasStrokeLayer.tsx.md)
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](ink/InkTools.tsx.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](ink/useInkSurface.ts.md)
- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](selection/CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](selection/useCanvasDrag.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](selection/useCanvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/selection/useRubberBand.ts`](selection/useRubberBand.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasHistory.ts`](useCanvasHistory.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasPointer.ts`](useCanvasPointer.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasTextNotes.ts`](useCanvasTextNotes.ts.md)
- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](useCollaborativeCanvas.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useUndoRedoKeys.ts`](../../../hooks/useUndoRedoKeys.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasBounds.ts`](../../../lib/domain/canvasBounds.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](../../../lib/domain/diagramGeometry.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CompanionCanvas.tsx`](CompanionCanvas.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/SharedCanvas.tsx`](SharedCanvas.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CollaborativeCanvasEditor`](#interface-CollaborativeCanvasEditor) | function | ×3 | ×3 | A canvas synced with the server, with a warning and Retry while edits are not stored. | `src/frontend/features/editor/canvas/CanvasEditor.tsx:425-449` |
| [`CanvasEditor`](#interface-CanvasEditor) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/CanvasEditor.tsx:84-384` |
| [`CanvasEditorProps`](#interface-CanvasEditorProps) | interface | ×0 | ×0 |  | `src/frontend/features/editor/canvas/CanvasEditor.tsx:53-65` |

<a id="interface-CollaborativeCanvasEditor"></a>

**`CollaborativeCanvasEditor`** · `src/frontend/features/editor/canvas/CanvasEditor.tsx:425-449` · function · ×3 files · ×3 uses

```tsx
export function CollaborativeCanvasEditor({ endpoint, className, loadFailureMessage = "Failed to load this canvas.", loadStateSize = "fill", ...props }: CollaborativeCanvasEditorProps)
```

A canvas synced with the server, with a warning and Retry while edits are not stored.

<a id="interface-CanvasEditor"></a>

**`CanvasEditor`** · `src/frontend/features/editor/canvas/CanvasEditor.tsx:84-384` · function · ×1 files · ×1 uses

```tsx
export function CanvasEditor({ doc, onChange, slug, docPath, depth = 0, hostScale = 1, isGuest = false }: CanvasEditorProps)
```

<a id="interface-CanvasEditorProps"></a>

**`CanvasEditorProps`** · `src/frontend/features/editor/canvas/CanvasEditor.tsx:53-65` · interface · ×0 files · ×0 uses

```tsx
export interface CanvasEditorProps
```
