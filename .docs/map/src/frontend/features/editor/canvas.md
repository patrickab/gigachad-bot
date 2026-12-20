# `src/frontend/features/editor/canvas`

?

## Parent

- [`src/frontend/features/editor/`](../editor.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`attachments/`](canvas/attachments.md)                            | ? |
| [`camera/`](canvas/camera.md)                                      | ? |
| [`ink/`](canvas/ink.md)                                            | ? |
| [`selection/`](canvas/selection.md)                                | ? |
| [`CanvasContextMenu.tsx`](canvas/CanvasContextMenu.tsx.md)         | ? |
| [`CanvasDocumentEditor.tsx`](canvas/CanvasDocumentEditor.tsx.md)   | Editor of a database-stored canvas: the collaboration hook loads and saves it. |
| [`CanvasEditor.tsx`](canvas/CanvasEditor.tsx.md)                   | The infinite pan/zoom canvas of ink, frames, attachments and text notes, plain or bound to a collaboration. |
| [`CanvasResizeHandle.tsx`](canvas/CanvasResizeHandle.tsx.md)       | ? |
| [`CanvasTextNote.tsx`](canvas/CanvasTextNote.tsx.md)               | ? |
| [`CanvasToolbar.tsx`](canvas/CanvasToolbar.tsx.md)                 | ? |
| [`CanvasWorkspace.tsx`](canvas/CanvasWorkspace.tsx.md)             | The canvas mode of a tab: the scratch canvas persisted from the last session, or the selected canvas document. |
| [`FileCanvasEditor.tsx`](canvas/FileCanvasEditor.tsx.md)           | Full-screen editor of a file-root canvas: loads through the file viewer and autosaves to the same file. |
| [`LazyCanvas.ts`](canvas/LazyCanvas.ts.md)                         | ? |
| [`SharedCanvas.tsx`](canvas/SharedCanvas.tsx.md)                   | A canvas opened through a share link: the owner's collaboration, through the link's routes. |
| [`exportCanvasPdf.ts`](canvas/exportCanvasPdf.ts.md)               | Stores a canvas's pages as a PDF in its project; kept for re-homing, no UI calls it at present. |
| [`useCanvasHistory.ts`](canvas/useCanvasHistory.ts.md)             | ? |
| [`useCanvasPointer.ts`](canvas/useCanvasPointer.ts.md)             | ? |
| [`useCanvasTextNotes.ts`](canvas/useCanvasTextNotes.ts.md)         | ? |
| [`useCanvasView.ts`](canvas/useCanvasView.ts.md)                   | ? |
| [`useCollaborativeCanvas.ts`](canvas/useCollaborativeCanvas.ts.md) | One canvas's collaboration: loads the snapshot, sends debounced per-entity mutations and applies the mutation stream. |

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
| [`SEPARATOR`](canvas/CanvasToolbar.tsx.md#interface-SEPARATOR) | constant | ×3 | ×4 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:14` |
| [`ToolButton`](canvas/CanvasToolbar.tsx.md#interface-ToolButton) | unknown | ×2 | ×5 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |
| [`splitHighlights`](canvas/ink/canvasInk.ts.md#interface-splitHighlights) | function | ×2 | ×2 | Strokes split into the translucent highlight layer and the pen ink drawn over it. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:93-95` |
| [`toolButton`](canvas/CanvasToolbar.tsx.md#interface-toolButton) | unknown | ×2 | ×2 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |
| [`useCanvasView`](canvas/useCanvasView.ts.md#interface-useCanvasView) | function | ×2 | ×2 | Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other. | `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` |
| [`CanvasCaptureContext`](canvas/LazyCanvas.ts.md#interface-CanvasCaptureContext) | constant | ×1 | ×2 | Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not… | `src/frontend/features/editor/canvas/LazyCanvas.ts:7` |
| [`DEFAULT_PEN_COLOR`](canvas/ink/canvasInk.ts.md#interface-DEFAULT_PEN_COLOR) | constant | ×1 | ×1 | Stored colour of the default pen, displayed in the theme's text colour. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:31` |
| [`ERASER_RADIUS_PX`](canvas/ink/canvasInk.ts.md#interface-ERASER_RADIUS_PX) | constant | ×1 | ×1 | Eraser radius in screen px. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:34` |
| [`InkTools`](canvas/CanvasToolbar.tsx.md#interface-InkTools) | unknown | ×1 | ×1 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |
| [`LazyCanvasDocumentEditor`](canvas/LazyCanvas.ts.md#interface-LazyCanvasDocumentEditor) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:15-18` |
| [`LazyCanvasWorkspace`](canvas/LazyCanvas.ts.md#interface-LazyCanvasWorkspace) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull the canvas editor (ink, camera, attachments,… | `src/frontend/features/editor/canvas/LazyCanvas.ts:10-13` |
| [`LazyFileCanvasEditor`](canvas/LazyCanvas.ts.md#interface-LazyFileCanvasEditor) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:20-23` |
| [`LazySharedCanvas`](canvas/LazyCanvas.ts.md#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` |
| [`UndoRedoButtons`](canvas/CanvasToolbar.tsx.md#interface-UndoRedoButtons) | unknown | ×1 | ×1 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |
| [`appendPointerSamples`](canvas/ink/canvasInk.ts.md#interface-appendPointerSamples) | function | ×1 | ×1 | Appends every coalesced sample of a pointer move: they carry the pen's full sample rate (~240Hz) instead of one point… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:58-60` |
| [`finishStroke`](canvas/ink/canvasInk.ts.md#interface-finishStroke) | function | ×1 | ×1 | Closes a stroke's points and returns them, or null when too short to keep. pointercancel and lostpointercapture carry… | `src/frontend/features/editor/canvas/ink/canvasInk.ts:67-70` |
| [`newStroke`](canvas/ink/canvasInk.ts.md#interface-newStroke) | function | ×1 | ×1 | New stroke of the given ink. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:88-90` |
| [`pointerInkRole`](canvas/ink/canvasInk.ts.md#interface-pointerInkRole) | function | ×1 | ×1 | What a press does with ink, shared by the canvas and the PDF viewer. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:79-85` |
| [`pointerSample`](canvas/ink/canvasInk.ts.md#interface-pointerSample) | function | ×1 | ×1 | Stroke sample at a pointer position: its point in stroke units plus the pen pressure. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:52-55` |
| [`strokesAfterErase`](canvas/ink/canvasInk.ts.md#interface-strokesAfterErase) | function | ×1 | ×1 | Strokes that survive an eraser of radius `threshold` centred at (ex, ey), all in canvas units. | `src/frontend/features/editor/canvas/ink/canvasInk.ts:124-135` |
| [`useCanvasHistory`](canvas/useCanvasHistory.ts.md#interface-useCanvasHistory) | function | ×1 | ×1 | Undo/redo for one canvas, one entry per local gesture: the doc before it and its latest write. Travelling diffs the two… | `src/frontend/features/editor/canvas/useCanvasHistory.ts:19-95` |
| [`useCollaborativeCanvas`](canvas/useCollaborativeCanvas.ts.md#interface-useCollaborativeCanvas) | function | ×1 | ×1 | Server-sequenced collaboration for one `.canvas` document. POSTs only acknowledge the revision holding a batch; the… | `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:93-249` |
| [`useInkSettings`](canvas/CanvasToolbar.tsx.md#interface-useInkSettings) | unknown | ×1 | ×1 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx` |

**`SEPARATOR`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:14` · constant · ×3 files · ×4 uses

```tsx
export const SEPARATOR
```

**`ToolButton`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×2 files · ×5 uses

**`splitHighlights`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:93-95` · function · ×2 files · ×2 uses

```ts
export function splitHighlights<Stroke extends StrokeData>(strokes: readonly Stroke[]): { highlights: Stroke[]; pen: Stroke[] }
```

Strokes split into the translucent highlight layer and the pen ink drawn over it.

**`toolButton`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×2 files · ×2 uses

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

**`DEFAULT_PEN_COLOR`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:31` · constant · ×1 files · ×1 uses

```ts
export const DEFAULT_PEN_COLOR
```

Stored colour of the default pen, displayed in the theme's text colour.

**`ERASER_RADIUS_PX`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:34` · constant · ×1 files · ×1 uses

```ts
export const ERASER_RADIUS_PX
```

Eraser radius in screen px.

**`InkTools`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×1 files · ×1 uses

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

**`UndoRedoButtons`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×1 files · ×1 uses

**`appendPointerSamples`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:58-60` · function · ×1 files · ×1 uses

```ts
export function appendPointerSamples(points: number[][], e: PointerEvent, toPoint: (clientX: number, clientY: number) => readonly number[]): void
```

Appends every coalesced sample of a pointer move: they carry the pen's full sample rate (~240Hz) instead of one point per frame.

**`finishStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:67-70` · function · ×1 files · ×1 uses

```ts
export function finishStroke(points: number[][], e: { type: string; clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[][] | null
```

Closes a stroke's points and returns them, or null when too short to keep. pointercancel and
lostpointercapture carry no usable final position (often 0, 0, a diagonal to the origin), so
only pointerup appends one and the latest move sample is otherwise the end.

**`newStroke`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:88-90` · function · ×1 files · ×1 uses

```ts
export function newStroke(points: number[][], { color, width, highlight }: { color: string; width: number; highlight: boolean }): StrokeData
```

New stroke of the given ink.

**`pointerInkRole`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:79-85` · function · ×1 files · ×1 uses

```ts
export function pointerInkRole(e: { pointerType: string; button: number; buttons: number }, tool: InkTool | null): "draw" | "erase" | null
```

What a press does with ink, shared by the canvas and the PDF viewer.

- Touch never inks, it pans and zooms
- The pen's eraser end always erases
- Otherwise only the primary button inks: the selected tool decides, a stylus writes even without one, the mouse needs one

**`pointerSample`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:52-55` · function · ×1 files · ×1 uses

```ts
export function pointerSample(e: { clientX: number; clientY: number; pressure: number }, toPoint: (clientX: number, clientY: number) => readonly number[]): number[]
```

Stroke sample at a pointer position: its point in stroke units plus the pen pressure.

**`strokesAfterErase`** · `src/frontend/features/editor/canvas/ink/canvasInk.ts:124-135` · function · ×1 files · ×1 uses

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

**`useCollaborativeCanvas`** · `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:93-249` · function · ×1 files · ×1 uses

```ts
export function useCollaborativeCanvas(endpoint: CanvasEndpoint): CollaborativeCanvas
```

Server-sequenced collaboration for one `.canvas` document. POSTs only acknowledge
the revision holding a batch; the gapless stream is the single source of content.

**`useInkSettings`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx` · unknown · ×1 files · ×1 uses
