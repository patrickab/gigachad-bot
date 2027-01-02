# `src/frontend/features/editor/canvas`

The infinite drawing canvas: ink, diagrams, text notes, images and live document windows, edited together live.

The same editing surface serves every place a canvas is edited on the desktop: a canvas in the database, one kept as a file on disk, one opened through a share link, a stored canvas beside a tab's surface in a window or side panel, and canvases nested inside others.

`CanvasEditor.tsx` holds no document itself: it joins camera, ink, diagram shapes, selection and attachments and reports each edit to its owner. Local edits pass through `useCanvasHistory.ts`, which records gestures so that undo spares changes other people made afterwards; an undo or redo that removes an attachment window first has the window's open editors save, and is not taken when that save is refused. For database and shared canvases, and for nested ones that refer to a canvas in the database, the collaboration-bound editor in the same file takes the document from `useCollaborativeCanvas.ts`, which shows the edit at once, sends it as small changes and applies the server's ordered stream of accepted ones. When the network fails it retries a limited number of times and keeps the canvas editable, and the editor shows a line with Retry while the sync is interrupted or offline; edits still unsent when a canvas closes are sent on while the page stays. A canvas file opened on its own has no live sync: it is autosaved as a whole and read again when it changes on disk while nothing is unsaved; a save refused because the file changed elsewhere stops the autosave until the user replaces the file, and a drawing whose save failed or was refused is kept in the browser and restored on reopening. A rename of the open file keeps the drawing, which is then saved to the new path (`FileCanvasEditor.tsx`). A failed action such as a rename or a screenshot is told in one line the user can dismiss (`canvasFailures.tsx`). The unsaved canvas that older builds kept in browser storage is stored as a canvas at app start (`oldScratch.ts`). Zoom, selection and undo steps live in the open editor and are lost when it closes. So that a large canvas shows soon, its first picture holds only the ink and text notes in view, and the rest is drawn right after.

## Boundaries

- Code outside opens the canvas editors through `LazyCanvas.ts`, which must import canvas code only dynamically, so the editor stays out of other bundles
- Document writes inside the editor go through the canvas history, otherwise two writes before the next render lose one of them
- The PDF viewer builds on the ink rules and ink controls, history and live sync here, so a change to them reaches it too
- Attachment windows must not import the editor for nested canvases: it is passed to them as a function to avoid an import cycle

## Where to change

- Add a new kind of content that can be placed on a canvas: `src/frontend/features/editor/canvas/CanvasEditor.tsx`, `src/frontend/features/editor/canvas/attachments`
- Change what the mouse, pen or its side button does: `src/frontend/features/editor/canvas/ink/canvasInk.ts`, `src/frontend/features/editor/canvas/ink/useInkSurface.ts`, `src/frontend/features/editor/canvas/useCanvasPointer.ts`
- Make a canvas with much ink open, pan or zoom faster: `src/frontend/features/editor/canvas/CanvasEditor.tsx`, `src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`, `src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx`
- Change live sync, retries or offline behaviour: `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`
- Change how a canvas is loaded or saved for one kind of storage: `src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`, `src/frontend/features/editor/canvas/FileCanvasEditor.tsx`, `src/frontend/features/editor/canvas/SharedCanvas.tsx`
- Bring PDF export of a canvas back into the app: `src/frontend/features/editor/canvas/exportCanvasPdf.ts`

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`attachments/`](canvas/attachments.md)                            | Content placed on a drawing canvas besides ink: pages, images, and live windows with PDFs, documents or canvases. |
| [`camera/`](canvas/camera.md)                                      | Pan and zoom of the drawing canvas, with the dotted background grid that moves along. |
| [`diagram/`](canvas/diagram.md)                                    | ? |
| [`ink/`](canvas/ink.md)                                            | Handwriting on the canvas: pen settings and controls, pointer input turned into strokes, and drawing the finished ones. |
| [`selection/`](canvas/selection.md)                                | Selecting, moving and resizing things on the canvas: lasso for ink and shapes, drags for frames, windows and notes. |
| [`CanvasDocumentEditor.tsx`](canvas/CanvasDocumentEditor.tsx.md)   | Full-screen editor for a canvas stored in the database, synced live with other clients. |
| [`CanvasEditor.tsx`](canvas/CanvasEditor.tsx.md)                   | The infinite pan and zoom canvas itself: assembles ink, diagrams, frames, attachment windows, text notes and toolbar. |
| [`CanvasResizeHandle.tsx`](canvas/CanvasResizeHandle.tsx.md)       | The corner grip that resizes text notes and attachment windows on the canvas. |
| [`CanvasTextNote.tsx`](canvas/CanvasTextNote.tsx.md)               | A text note on the canvas: rendered Markdown that turns into its source text while edited. |
| [`CanvasToolMenu.tsx`](canvas/CanvasToolMenu.tsx.md)               | The tools a pen with its buttons does not need, behind one menu, and the button that puts the chosen one away. |
| [`CanvasToolbar.tsx`](canvas/CanvasToolbar.tsx.md)                 | The desktop canvas toolbar: add menu, ink tools, lasso and screenshot selection, undo, redo and zoom. |
| [`CompanionCanvas.tsx`](canvas/CompanionCanvas.tsx.md)             | Shows a stored drawing canvas in a window or side panel beside the tab's main content. |
| [`FileCanvasEditor.tsx`](canvas/FileCanvasEditor.tsx.md)           | Editor for a canvas kept as a file in a file root, autosaving back to that file. |
| [`LazyCanvas.ts`](canvas/LazyCanvas.ts.md)                         | Loads the canvas editors on demand, so pages that only might show a canvas stay small. |
| [`SharedCanvas.tsx`](canvas/SharedCanvas.tsx.md)                   | The canvas a visitor sees and edits after opening a share link. |
| [`canvas.css`](canvas/canvas.css.md)                               | Styles the drawing canvas's paper surface and the title bars of the windows on it. |
| [`canvasFailures.tsx`](canvas/canvasFailures.tsx.md)               | Keeps the latest failed action of a drawing canvas and shows it where it belongs. |
| [`exportCanvasPdf.ts`](canvas/exportCanvasPdf.ts.md)               | Exports a canvas's pages as a PDF file into its project; currently not reachable from the UI. |
| [`oldScratch.ts`](canvas/oldScratch.ts.md)                         | Moves the unsaved scratch canvas that older builds kept in the browser into a stored canvas. |
| [`useCanvasHistory.ts`](canvas/useCanvasHistory.ts.md)             | Undo and redo for a canvas or annotated PDF, sparing the edits other people make during or after a step. |
| [`useCanvasPointer.ts`](canvas/useCanvasPointer.ts.md)             | Decides what a press on the canvas background does: pan, clear the selection or trigger the pen button's tools. |
| [`useCanvasTextNotes.ts`](canvas/useCanvasTextNotes.ts.md)         | Creates and edits the canvas's text notes: typing on the bare canvas starts one at the pointer. |
| [`useCollaborativeCanvas.ts`](canvas/useCollaborativeCanvas.ts.md) | Keeps one canvas in sync with the server, so several clients can edit it at the same time. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/pdf/`](../../components/content/pdf.md)
- [`src/frontend/components/diagram/`](../../components/diagram.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../../components/ui/snap-view.md)
- [`src/frontend/components/ui/top-bar/`](../../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/editor/architecture/`](architecture.md)
- [`src/frontend/features/editor/pdf/`](pdf.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/perf/`](../../lib/perf.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/app/share/`](../../app/share.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/editor/pdf/`](pdf.md)
- [`src/frontend/features/mobile/canvas/`](../mobile/canvas.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCollaborativeCanvas`](canvas/useCollaborativeCanvas.ts.md#interface-useCollaborativeCanvas) | function | ×2 | ×2 |  | `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:72-243` |
| [`CanvasCaptureContext`](canvas/LazyCanvas.ts.md#interface-CanvasCaptureContext) | constant | ×1 | ×2 | Receives every canvas screenshot as a PNG, e.g. to attach it to a chat. Here, so that its provider stays out of the… | `src/frontend/features/editor/canvas/LazyCanvas.ts:8` |
| [`ERASER_RADIUS_PX`](canvas/ink/canvasInk.ts.md#interface-ERASER_RADIUS_PX) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:39` |
| [`InkTools`](canvas/ink/InkTools.tsx.md#interface-InkTools) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/InkTools.tsx:126-136` |
| [`LazyCanvasDocumentEditor`](canvas/LazyCanvas.ts.md#interface-LazyCanvasDocumentEditor) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:12` |
| [`LazyCompanionCanvas`](canvas/LazyCanvas.ts.md#interface-LazyCompanionCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:10` |
| [`LazyFileCanvasEditor`](canvas/LazyCanvas.ts.md#interface-LazyFileCanvasEditor) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:14` |
| [`LazySharedCanvas`](canvas/LazyCanvas.ts.md#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:16` |
| [`appendPointerSamples`](canvas/ink/canvasInk.ts.md#interface-appendPointerSamples) | function | ×1 | ×1 | Coalesced events carry the pen's full sample rate instead of one point per frame | `src/frontend/features/editor/canvas/ink/canvasInk.ts:54-56` |
| [`finishStroke`](canvas/ink/canvasInk.ts.md#interface-finishStroke) | function | ×1 | ×1 | The finished stroke's points, or null when too short to keep. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:59-63` |
| [`newStroke`](canvas/ink/canvasInk.ts.md#interface-newStroke) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:79-81` |
| [`pointerInkRole`](canvas/ink/canvasInk.ts.md#interface-pointerInkRole) | function | ×1 | ×1 | What a press does with ink. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:71-77` |
| [`pointerSample`](canvas/ink/canvasInk.ts.md#interface-pointerSample) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/ink/canvasInk.ts:48-51` |
| [`storeOldScratch`](canvas/oldScratch.ts.md#interface-storeOldScratch) | function | ×1 | ×1 | Stores it as `Scratch &lt;date>`. It leaves `localStorage` only once the server stored it; text `parseCanvasDoc` refuses… | `src/frontend/features/editor/canvas/oldScratch.ts:14-23` |
| [`strokesAfterErase`](canvas/ink/canvasInk.ts.md#interface-strokesAfterErase) | function | ×1 | ×1 | The strokes that survive an eraser of radius `threshold` at (ex, ey), all in canvas units. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:101-107` |
| [`useCanvasHistory`](canvas/useCanvasHistory.ts.md#interface-useCanvasHistory) | function | ×1 | ×1 | Every local write of the document goes through here. Undo and redo replay only the gesture's own changes, so what… | `src/frontend/features/editor/canvas/useCanvasHistory.ts:38-126` |
| [`useInkSettings`](canvas/ink/InkTools.tsx.md#interface-useInkSettings) | function | ×1 | ×1 | Pen and highlighter keep their own colour, the size applies to both. | `src/frontend/features/editor/canvas/ink/InkTools.tsx:95-110` |

**`useCollaborativeCanvas`** · `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:72-243` · function · ×2 files · ×2 uses

```ts
export function useCollaborativeCanvas(endpoint: CanvasEndpoint): CollaborativeCanvas
```

**`CanvasCaptureContext`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:8` · constant · ×1 files · ×2 uses

```ts
export const CanvasCaptureContext
```

Receives every canvas screenshot as a PNG, e.g. to attach it to a chat. Here, so that its provider stays out of the canvas bundle.

**`ERASER_RADIUS_PX`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:39` · constant · ×1 files · ×1 uses

```ts
export const ERASER_RADIUS_PX
```

**`InkTools`** · `src/frontend/features/editor/canvas/ink/InkTools.tsx:126-136` · function · ×1 files · ×1 uses

```tsx
export function InkTools({ ink }: { ink: InkSettings })
```

**`LazyCanvasDocumentEditor`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:12` · constant · ×1 files · ×1 uses

```ts
export const LazyCanvasDocumentEditor
```

**`LazyCompanionCanvas`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:10` · constant · ×1 files · ×1 uses

```ts
export const LazyCompanionCanvas
```

**`LazyFileCanvasEditor`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:14` · constant · ×1 files · ×1 uses

```ts
export const LazyFileCanvasEditor
```

**`LazySharedCanvas`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:16` · constant · ×1 files · ×1 uses

```ts
export const LazySharedCanvas
```

**`appendPointerSamples`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:54-56` · function · ×1 files · ×1 uses

```ts
export function appendPointerSamples(points: number[][], e: PointerEvent, toPoint: (clientX: number, clientY: number) => readonly number[]): void
```

Coalesced events carry the pen's full sample rate instead of one point per frame

**`finishStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:59-63` · function · ×1 files · ×1 uses

```ts
export function finishStroke(points: number[][], e: { type: string; clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[][] | null
```

The finished stroke's points, or null when too short to keep.

**`newStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:79-81` · function · ×1 files · ×1 uses

```ts
export function newStroke(points: number[][], { color, width, highlight }: { color: string; width: number; highlight: boolean }): StrokeData
```

**`pointerInkRole`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:71-77` · function · ×1 files · ×1 uses

```ts
export function pointerInkRole(e: { pointerType: string; button: number; buttons: number }, tool: InkTool | null): "draw" | "erase" | null
```

What a press does with ink.

- Touch never inks, the pen's eraser end always erases
- Otherwise only the primary button inks: a stylus even without a selected tool, the mouse needs one

**`pointerSample`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:48-51` · function · ×1 files · ×1 uses

```ts
export function pointerSample(e: { clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[]
```

**`storeOldScratch`** · `src/frontend/features/editor/canvas/oldScratch.ts:14-23` · function · ×1 files · ×1 uses

```ts
export async function storeOldScratch(): Promise<void>
```

Stores it as `Scratch <date>`. It leaves `localStorage` only once the server stored it; text `parseCanvasDoc` refuses stays.

**`strokesAfterErase`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:101-107` · function · ×1 files · ×1 uses

```ts
export function strokesAfterErase<Stroke extends StrokeData>(strokes: Stroke[], ex: number, ey: number, threshold: number): Stroke[]
```

The strokes that survive an eraser of radius `threshold` at (ex, ey), all in canvas units.

**`useCanvasHistory`** · `src/frontend/features/editor/canvas/useCanvasHistory.ts:38-126` · function · ×1 files · ×1 uses

```ts
export function useCanvasHistory(doc: CanvasDocument, onChange: (doc: CanvasDocument) => void)
```

Every local write of the document goes through here. Undo and redo replay only the gesture's own changes,
so what others changed stays, and return whether there was a step to take.

**`useInkSettings`** · `src/frontend/features/editor/canvas/ink/InkTools.tsx:95-110` · function · ×1 files · ×1 uses

```tsx
export function useInkSettings(): InkSettings
```

Pen and highlighter keep their own colour, the size applies to both.
