# `src/frontend/features/editor/canvas`

The infinite drawing canvas: handwriting, text notes, pages, images and live document windows, edited together live.

The same editing surface serves every place a canvas is edited on the desktop: an unsaved scratch canvas in the browser, a canvas in the database, one kept as a file on disk, one opened through a share link, and canvases nested inside others.

A wrapper per case loads the document and mounts `CanvasEditor.tsx`, which holds no document itself: it joins camera, ink, selection and attachments and reports each edit to its owner. Local edits pass through `useCanvasHistory.ts`, which records gestures so that undo spares changes other people made afterwards. For database and shared canvases, and for nested ones that refer to a canvas in the database, `useCollaborativeCanvas.ts` shows the edit at once, sends it as small changes and applies the server's ordered stream of accepted ones; when the network fails it retries a limited number of times and keeps the canvas editable. A canvas file opened on its own has no live sync: it is autosaved as a whole and read again when it changes on disk while nothing is unsaved. Zoom, selection and undo steps live in the open editor and are lost when it closes.

## Boundaries

- Code outside opens the canvas editors through `LazyCanvas.ts`, which must import canvas code only dynamically, so the editor stays out of other bundles
- Document writes inside the editor go through the canvas history, otherwise two writes before the next render lose one of them
- The PDF viewer builds on the ink rules, toolbar parts, history and live sync here, and the architecture editor on the toolbar parts, so a change to them reaches those too
- Attachment windows must not import the editor for nested canvases: it is passed to them as a function to avoid an import cycle

## Where to change

- Add a new kind of content that can be placed on a canvas: `src/frontend/features/editor/canvas/CanvasEditor.tsx`, `src/frontend/features/editor/canvas/attachments`
- Change what the mouse, pen or its side button does: `src/frontend/features/editor/canvas/ink/canvasInk.ts`, `src/frontend/features/editor/canvas/ink/useInkSurface.ts`, `src/frontend/features/editor/canvas/useCanvasPointer.ts`
- Change live sync, retries or offline behaviour: `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`
- Change how a canvas is loaded or saved for one kind of storage: `src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`, `src/frontend/features/editor/canvas/CanvasWorkspace.tsx`, `src/frontend/features/editor/canvas/FileCanvasEditor.tsx`, `src/frontend/features/editor/canvas/SharedCanvas.tsx`
- Bring PDF export of a canvas back into the app: `src/frontend/features/editor/canvas/exportCanvasPdf.ts`

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`attachments/`](canvas/attachments.md)                            | Content placed on a drawing canvas besides ink: pages, images, and live windows with PDFs, documents or canvases. |
| [`camera/`](canvas/camera.md)                                      | Pan and zoom of the drawing canvas, with the dotted background grid that moves along. |
| [`ink/`](canvas/ink.md)                                            | Handwriting on the canvas: turns pen, mouse and eraser input into strokes and draws the finished ones. |
| [`selection/`](canvas/selection.md)                                | Selecting, moving and resizing things on the canvas: lasso for ink, drags for frames, windows and text notes. |
| [`CanvasContextMenu.tsx`](canvas/CanvasContextMenu.tsx.md)         | The canvas's long-press menu, offering to paste a clipboard image at the pressed point. |
| [`CanvasDocumentEditor.tsx`](canvas/CanvasDocumentEditor.tsx.md)   | Full-screen editor for a canvas stored in the database, synced live with other clients. |
| [`CanvasEditor.tsx`](canvas/CanvasEditor.tsx.md)                   | The infinite pan and zoom canvas itself: assembles ink, frames, attachment windows, text notes and toolbar. |
| [`CanvasResizeHandle.tsx`](canvas/CanvasResizeHandle.tsx.md)       | The corner grip that resizes text notes and attachment windows on the canvas. |
| [`CanvasTextNote.tsx`](canvas/CanvasTextNote.tsx.md)               | A text note on the canvas: rendered Markdown that turns into its source text while edited. |
| [`CanvasToolbar.tsx`](canvas/CanvasToolbar.tsx.md)                 | The canvas toolbar and its reusable parts: ink tools with colour and width, select, capture, undo and redo. |
| [`CanvasWorkspace.tsx`](canvas/CanvasWorkspace.tsx.md)             | The canvas mode of a tab: an unsaved scratch canvas, or the canvas document the user selected. |
| [`FileCanvasEditor.tsx`](canvas/FileCanvasEditor.tsx.md)           | Full-screen editor for a canvas kept as a file in a file root, autosaving back to that file. |
| [`LazyCanvas.ts`](canvas/LazyCanvas.ts.md)                         | Loads the canvas editors on demand, so pages that only might show a canvas stay small. |
| [`SharedCanvas.tsx`](canvas/SharedCanvas.tsx.md)                   | The canvas a visitor sees and edits after opening a share link. |
| [`exportCanvasPdf.ts`](canvas/exportCanvasPdf.ts.md)               | Exports a canvas's pages as a PDF file into its project; currently not reachable from the UI. |
| [`useCanvasHistory.ts`](canvas/useCanvasHistory.ts.md)             | Undo and redo for one canvas, built so that undoing spares the edits other people make during or after the step. |
| [`useCanvasPointer.ts`](canvas/useCanvasPointer.ts.md)             | Decides what a press on the canvas background does: pan, clear the selection or trigger the pen button's tools. |
| [`useCanvasTextNotes.ts`](canvas/useCanvasTextNotes.ts.md)         | Creates and edits the canvas's text notes: typing on the bare canvas starts one at the pointer. |
| [`useCanvasView.ts`](canvas/useCanvasView.ts.md)                   | Tracks what a tab's canvas mode shows: a canvas, the scratch canvas or a project's architecture diagram. |
| [`useCollaborativeCanvas.ts`](canvas/useCollaborativeCanvas.ts.md) | Keeps one canvas in sync with the server, so several clients can edit it at the same time. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/editor/architecture/`](architecture.md)
- [`src/frontend/features/editor/pdf/`](pdf.md)
- [`src/frontend/features/navigation/`](../navigation.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/app/share/`](../../app/share.md)
- [`src/frontend/features/editor/`](../editor.md)
- [`src/frontend/features/editor/architecture/`](architecture.md)
- [`src/frontend/features/editor/pdf/`](pdf.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SEPARATOR`](canvas/CanvasToolbar.tsx.md#interface-SEPARATOR) | constant | ×3 | ×4 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:16` |
| [`ToolButton`](canvas/CanvasToolbar.tsx.md#interface-ToolButton) | function | ×2 | ×5 | Icon-only toolbar button. `active` styles it as the selected tool, `toggle` also reports that as aria-pressed. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:156-167` |
| [`toolButton`](canvas/CanvasToolbar.tsx.md#interface-toolButton) | constant | ×2 | ×2 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:153` |
| [`useCanvasView`](canvas/useCanvasView.ts.md#interface-useCanvasView) | function | ×2 | ×2 | Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other. | `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` |
| [`CanvasCaptureContext`](canvas/LazyCanvas.ts.md#interface-CanvasCaptureContext) | constant | ×1 | ×2 | Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not… | `src/frontend/features/editor/canvas/LazyCanvas.ts:7` |
| [`ERASER_RADIUS_PX`](canvas/ink/canvasInk.ts.md#interface-ERASER_RADIUS_PX) | constant | ×1 | ×1 | Eraser radius in screen px. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:33` |
| [`InkTools`](canvas/CanvasToolbar.tsx.md#interface-InkTools) | function | ×1 | ×1 | Pen, highlighter and eraser, stroke width and the selected tool's colour. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:121-136` |
| [`LazyCanvasDocumentEditor`](canvas/LazyCanvas.ts.md#interface-LazyCanvasDocumentEditor) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:15-18` |
| [`LazyCanvasWorkspace`](canvas/LazyCanvas.ts.md#interface-LazyCanvasWorkspace) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull the canvas editor (ink, camera, attachments,… | `src/frontend/features/editor/canvas/LazyCanvas.ts:10-13` |
| [`LazyFileCanvasEditor`](canvas/LazyCanvas.ts.md#interface-LazyFileCanvasEditor) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:20-23` |
| [`LazySharedCanvas`](canvas/LazyCanvas.ts.md#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` |
| [`UndoRedoButtons`](canvas/CanvasToolbar.tsx.md#interface-UndoRedoButtons) | function | ×1 | ×1 | Undo and Redo, with `separator` between them. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:170-183` |
| [`appendPointerSamples`](canvas/ink/canvasInk.ts.md#interface-appendPointerSamples) | function | ×1 | ×1 | Appends every coalesced sample of a pointer move: they carry the pen's full sample rate (~240Hz) instead of one point… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:52-54` |
| [`finishStroke`](canvas/ink/canvasInk.ts.md#interface-finishStroke) | function | ×1 | ×1 | Closes a stroke's points and returns them, or null when too short to keep. pointercancel and lostpointercapture carry… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:61-64` |
| [`newStroke`](canvas/ink/canvasInk.ts.md#interface-newStroke) | function | ×1 | ×1 | New stroke of the given ink. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:82-84` |
| [`pointerInkRole`](canvas/ink/canvasInk.ts.md#interface-pointerInkRole) | function | ×1 | ×1 | What a press does with ink, shared by the canvas and the PDF viewer. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:73-79` |
| [`pointerSample`](canvas/ink/canvasInk.ts.md#interface-pointerSample) | function | ×1 | ×1 | Stroke sample at a pointer position: its point in stroke units plus the pen pressure. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:46-49` |
| [`strokesAfterErase`](canvas/ink/canvasInk.ts.md#interface-strokesAfterErase) | function | ×1 | ×1 | Strokes that survive an eraser of radius `threshold` centred at (ex, ey), all in canvas units. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:113-124` |
| [`useCanvasHistory`](canvas/useCanvasHistory.ts.md#interface-useCanvasHistory) | function | ×1 | ×1 | Undo/redo for one canvas, one entry per local gesture: the doc before it and its latest write. Travelling diffs the two… | `src/frontend/features/editor/canvas/useCanvasHistory.ts:19-95` |
| [`useCollaborativeCanvas`](canvas/useCollaborativeCanvas.ts.md#interface-useCollaborativeCanvas) | function | ×1 | ×1 | Server-sequenced collaboration for one `.canvas` document. POSTs only acknowledge the revision holding a batch; the… | `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:76-233` |
| [`useInkSettings`](canvas/CanvasToolbar.tsx.md#interface-useInkSettings) | function | ×1 | ×1 | Ink tool state: pen and highlighter keep their own colour, the size applies to both. | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:103-118` |

**`SEPARATOR`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:16` · constant · ×3 files · ×4 uses

```tsx
export const SEPARATOR
```

**`ToolButton`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:156-167` · function · ×2 files · ×5 uses

```tsx
export function ToolButton({ icon: Icon, label, active = false, toggle = false, ...props }: {
  icon: LucideIcon
  label: string
  active?: boolean
  toggle?: boolean
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label" | "aria-pressed" | "className" | "children">)
```

Icon-only toolbar button. `active` styles it as the selected tool, `toggle` also reports that as aria-pressed.

**`toolButton`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:153` · constant · ×2 files · ×2 uses

```tsx
export const toolButton
```

**`useCanvasView`** · `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` · function · ×2 files · ×2 uses

```ts
export function useCanvasView(): CanvasViewState
```

Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other.

**`CanvasCaptureContext`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:7` · constant · ×1 files · ×2 uses

```ts
export const CanvasCaptureContext
```

Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not beside the screenshot code, so its provider stays out of the canvas bundle.

**`ERASER_RADIUS_PX`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:33` · constant · ×1 files · ×1 uses

```ts
export const ERASER_RADIUS_PX
```

Eraser radius in screen px.

**`InkTools`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:121-136` · function · ×1 files · ×1 uses

```tsx
export function InkTools({ ink }: { ink: InkSettings })
```

Pen, highlighter and eraser, stroke width and the selected tool's colour.

**`LazyCanvasDocumentEditor`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:15-18` · constant · ×1 files · ×1 uses

```ts
export const LazyCanvasDocumentEditor
```

**`LazyCanvasWorkspace`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:10-13` · constant · ×1 files · ×1 uses

```ts
export const LazyCanvasWorkspace
```

Own module, like LazyAnnotatedPdfViewer: a static import would pull the canvas editor (ink, camera, attachments, mutation sync) into every importer's bundle.

**`LazyFileCanvasEditor`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:20-23` · constant · ×1 files · ×1 uses

```ts
export const LazyFileCanvasEditor
```

**`LazySharedCanvas`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` · constant · ×1 files · ×1 uses

```ts
export const LazySharedCanvas
```

**`UndoRedoButtons`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:170-183` · function · ×1 files · ×1 uses

```tsx
export function UndoRedoButtons({ onUndo, onRedo, canUndo, canRedo, separator }: {
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
  separator?: ReactNode
})
```

Undo and Redo, with `separator` between them.

**`appendPointerSamples`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function appendPointerSamples(points: number[][], e: PointerEvent, toPoint: (clientX: number, clientY: number) => readonly number[]): void
```

Appends every coalesced sample of a pointer move: they carry the pen's full sample rate (~240Hz) instead of one point per frame.

**`finishStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:61-64` · function · ×1 files · ×1 uses

```ts
export function finishStroke(points: number[][], e: { type: string; clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[][] | null
```

Closes a stroke's points and returns them, or null when too short to keep. pointercancel and
lostpointercapture carry no usable final position (often 0, 0, a diagonal to the origin), so
only pointerup appends one and the latest move sample is otherwise the end.

**`newStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:82-84` · function · ×1 files · ×1 uses

```ts
export function newStroke(points: number[][], { color, width, highlight }: { color: string; width: number; highlight: boolean }): StrokeData
```

New stroke of the given ink.

**`pointerInkRole`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:73-79` · function · ×1 files · ×1 uses

```ts
export function pointerInkRole(e: { pointerType: string; button: number; buttons: number }, tool: InkTool | null): "draw" | "erase" | null
```

What a press does with ink, shared by the canvas and the PDF viewer.

- Touch never inks, it pans and zooms
- The pen's eraser end always erases
- Otherwise only the primary button inks: the selected tool decides, a stylus writes even without one, the mouse needs one

**`pointerSample`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:46-49` · function · ×1 files · ×1 uses

```ts
export function pointerSample(e: { clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[]
```

Stroke sample at a pointer position: its point in stroke units plus the pen pressure.

**`strokesAfterErase`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:113-124` · function · ×1 files · ×1 uses

```ts
export function strokesAfterErase<Stroke extends StrokeData>(strokes: Stroke[], ex: number, ey: number, threshold: number): Stroke[]
```

Strokes that survive an eraser of radius `threshold` centred at (ex, ey), all in canvas units.

**`useCanvasHistory`** · `src/frontend/features/editor/canvas/useCanvasHistory.ts:19-95` · function · ×1 files · ×1 uses

```ts
export function useCanvasHistory(doc: CanvasDocument, onChange: (doc: CanvasDocument) => void)
```

Undo/redo for one canvas, one entry per local gesture: the doc before it and its latest write.
Travelling diffs the two and replays only that delta against the live document, so remote
entities (and later remote edits) stay intact — and a drag costs nothing extra per pointermove.
`undo` and `redo` return whether they travelled.

**`useCollaborativeCanvas`** · `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:76-233` · function · ×1 files · ×1 uses

```ts
export function useCollaborativeCanvas(endpoint: CanvasEndpoint): CollaborativeCanvas
```

Server-sequenced collaboration for one `.canvas` document. POSTs only acknowledge
the revision holding a batch; the gapless stream is the single source of content.

**`useInkSettings`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:103-118` · function · ×1 files · ×1 uses

```tsx
export function useInkSettings(): InkSettings
```

Ink tool state: pen and highlighter keep their own colour, the size applies to both.
