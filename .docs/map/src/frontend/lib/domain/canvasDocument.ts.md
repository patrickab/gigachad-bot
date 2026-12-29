# `src/frontend/lib/domain/canvasDocument.ts`

The canvas document model: what a canvas contains, how it loads, how changes are applied, compared and undone

A canvas holds pages and images, pen strokes, text notes and live file windows. The desktop editor, PDF annotations, exports and the phone viewer all share this model; a canvas file on disk is read and completed here. Edits of a stored canvas travel to the server as single-entity changes instead of whole documents, a canvas file on disk is saved whole, and undo replays recorded per-entity differences onto whatever the document has become since.

Consumes:
- Saved canvas JSON of version 1, whose strokes may lack ids and text notes sizes
- The backend's mutation protocol: singular entity names, upsert or delete, an accepted batch with its revision

Provides:
- Loading that adds missing stroke ids and note sizes, nested inline canvases included
- The per-entity difference between two documents, for saving and for history
- Undo and redo that leave alone what was edited since the recorded change
- A JSON equality that ignores key order

Invariants:
- Every entity needs a stable `id`: mutations, differences and history all match by it
- An upsert replaces the whole entity; it does not merge fields
- Unchanged collections keep their array reference; the history difference uses that to skip them
- Loading keeps top-level fields it does not know: a canvas file is saved whole, so a dropped field would be lost on disk
- Loading throws for invalid JSON, another version or entity lists that are not lists of objects, since a canvas shown as empty would be saved over the file; only blank text is a new, empty canvas

Facts:
- A canvas, or a nested inline one, that has a `pages`, `imageEmbeds` or `pdfEmbeds` key is refused as an unsupported old format, even when the list is empty
- The refusals follow `canonical_snapshot` in `src/lib/content/canvas_store.py`; callers have to catch them
- The version of a nested inline canvas is not checked
- A stroke without an id gets a random one on each load, so parsing the same text twice gives different ids
- Entities are compared as JSON values whatever their key order, because the server's log stores them as jsonb, which reorders keys
- Turning a PDF window's page is navigation: history ignores it, and undoing another change keeps the current page
- Frames are the artwork that gets rasterised into exports; attachments are live references

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](../../features/editor/canvas/CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../../features/editor/canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](../../features/editor/canvas/attachments/CanvasFrameView.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](../../features/editor/canvas/attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`](../../features/editor/canvas/attachments/useCanvasInsert.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](../../features/editor/canvas/attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/canvas/exportCanvasPdf.ts`](../../features/editor/canvas/exportCanvasPdf.ts.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](../../features/editor/canvas/ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](../../features/editor/canvas/ink/useInkSurface.ts.md)
- [`src/frontend/features/editor/canvas/oldScratch.ts`](../../features/editor/canvas/oldScratch.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](../../features/editor/canvas/selection/useCanvasDrag.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](../../features/editor/canvas/selection/useCanvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasHistory.ts`](../../features/editor/canvas/useCanvasHistory.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasTextNotes.ts`](../../features/editor/canvas/useCanvasTextNotes.ts.md)
- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](../../features/editor/canvas/useCollaborativeCanvas.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/pdfInk.ts`](../../features/editor/pdf/pdfInk.ts.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/canvas/canvasGeometry.ts`](../../features/mobile/canvas/canvasGeometry.ts.md)
- [`src/frontend/features/mobile/canvas/useCanvasDocument.ts`](../../features/mobile/canvas/useCanvasDocument.ts.md)
- [`src/frontend/features/notebook/notebookSync.ts`](../../features/notebook/notebookSync.ts.md)
- [`src/frontend/lib/canvasRender.ts`](../canvasRender.ts.md)
- [`src/frontend/lib/client/api/canvases.ts`](../client/api/canvases.ts.md)
- [`src/frontend/lib/client/streams/canvas.ts`](../client/streams/canvas.ts.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](canvasAttachments.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDocument`](#interface-CanvasDocument) | interface | ×15 | ×51 |  | `src/frontend/lib/domain/canvasDocument.ts:75-82` |
| [`CanvasAttachment`](#interface-CanvasAttachment) | type | ×6 | ×10 | A live window on a file or nested canvas, not part of the export. | `src/frontend/lib/domain/canvasDocument.ts:58` |
| [`CanvasFrame`](#interface-CanvasFrame) | interface | ×5 | ×5 | A page or image that is part of the artwork and so of the export. | `src/frontend/lib/domain/canvasDocument.ts:16-23` |
| [`FALLBACK_ASPECT`](#interface-FALLBACK_ASPECT) | constant | ×5 | ×6 | Height / width of an image or PDF until its real aspect is measured. | `src/frontend/lib/domain/canvasDocument.ts:9` |
| [`canvasEntityId`](#interface-canvasEntityId) | function | ×4 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:150-152` |
| [`parseCanvasDoc`](#interface-parseCanvasDoc) | function | ×4 | ×4 | Reads a saved canvas, adding missing stroke ids and note sizes; blank text is a new, empty one. Throws for anything… | `src/frontend/lib/domain/canvasDocument.ts:218-228` |
| [`A4_ASPECT`](#interface-A4_ASPECT) | constant | ×3 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:7` |
| [`CanvasMutation`](#interface-CanvasMutation) | interface | ×3 | ×8 | One canvas change: upsert sets `value` on entity `id`, delete omits it. | `src/frontend/lib/domain/canvasDocument.ts:108-114` |
| [`emptyCanvasDoc`](#interface-emptyCanvasDoc) | function | ×3 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:146-148` |
| [`A4_WIDTH`](#interface-A4_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:6` |
| [`AttachmentKind`](#interface-AttachmentKind) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:59` |
| [`AttachmentPatch`](#interface-AttachmentPatch) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:61` |
| [`CANVAS_ASPECT`](#interface-CANVAS_ASPECT) | constant | ×2 | ×3 | Height / width of a nested canvas window. | `src/frontend/lib/domain/canvasDocument.ts:11` |
| [`CANVAS_COLLECTIONS`](#interface-CANVAS_COLLECTIONS) | constant | ×2 | ×2 | The document's entity arrays, in the order mutations are derived in. | `src/frontend/lib/domain/canvasDocument.ts:87` |
| [`CanvasAcceptedBatch`](#interface-CanvasAcceptedBatch) | interface | ×2 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:116-120` |
| [`CanvasText`](#interface-CanvasText) | interface | ×2 | ×3 | A note in a resizable box, part of the export. | `src/frontend/lib/domain/canvasDocument.ts:64-73` |
| [`NestedCanvasAttachment`](#interface-NestedCanvasAttachment) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:40-44` |
| [`applyCanvasMutations`](#interface-applyCanvasMutations) | function | ×2 | ×4 | Copy of `document` with the upserts and deletes applied in order; unaffected collections stay the same arrays. | `src/frontend/lib/domain/canvasDocument.ts:128-144` |
| [`COLLECTION_KIND`](#interface-COLLECTION_KIND) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:100-105` |
| [`CanvasSnapshot`](#interface-CanvasSnapshot) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:122-125` |
| [`TEXT_DEFAULT_HEIGHT`](#interface-TEXT_DEFAULT_HEIGHT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:13` |
| [`TEXT_DEFAULT_WIDTH`](#interface-TEXT_DEFAULT_WIDTH) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:12` |
| [`diffEntities`](#interface-diffEntities) | function | ×1 | ×1 | The entities that differ between two lists, ignoring those `same` calls equal. Changed and new ones come first in… | `src/frontend/lib/domain/canvasDocument.ts:259-276` |
| [`historyChanges`](#interface-historyChanges) | function | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:292-299` |
| [`jsonEqual`](#interface-jsonEqual) | function | ×1 | ×7 | Whether two values are the same JSON. Key order does not count: the server returns stored entities with reordered keys. | `src/frontend/lib/domain/canvasDocument.ts:243-253` |
| [`omitKey`](#interface-omitKey) | function | ×1 | ×1 | Copy of `value` without `key`; the type stays that of `value`. | `src/frontend/lib/domain/canvasDocument.ts:174-176` |
| [`restoreHistory`](#interface-restoreHistory) | function | ×1 | ×2 | Undoes or redoes a recorded delta on the live document. A change whose entity was edited since is skipped; removed… | `src/frontend/lib/domain/canvasDocument.ts:305-339` |
| [`serializeCanvasDoc`](#interface-serializeCanvasDoc) | function | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:230-232` |
| [`ArchitectureAttachment`](#interface-ArchitectureAttachment) | type | ×0 | ×0 |  | `src/frontend/lib/domain/canvasDocument.ts:46-50` |
| [`CanvasCollection`](#interface-CanvasCollection) | type | ×0 | ×0 |  | `src/frontend/lib/domain/canvasDocument.ts:88` |
| [`DocumentAttachment`](#interface-DocumentAttachment) | type | ×0 | ×0 |  | `src/frontend/lib/domain/canvasDocument.ts:52-55` |
| [`KIND_COLLECTION`](#interface-KIND_COLLECTION) | constant | ×0 | ×0 |  | `src/frontend/lib/domain/canvasDocument.ts:93-98` |
| [`PdfAttachment`](#interface-PdfAttachment) | type | ×0 | ×0 |  | `src/frontend/lib/domain/canvasDocument.ts:34-38` |

<a id="interface-CanvasDocument"></a>

**`CanvasDocument`** · `src/frontend/lib/domain/canvasDocument.ts:75-82` · interface · ×15 files · ×51 uses

```ts
export interface CanvasDocument
```

<a id="interface-CanvasAttachment"></a>

**`CanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:58` · type · ×6 files · ×10 uses

```ts
export type CanvasAttachment
```

A live window on a file or nested canvas, not part of the export.

<a id="interface-CanvasFrame"></a>

**`CanvasFrame`** · `src/frontend/lib/domain/canvasDocument.ts:16-23` · interface · ×5 files · ×5 uses

```ts
export interface CanvasFrame
```

A page or image that is part of the artwork and so of the export.

<a id="interface-FALLBACK_ASPECT"></a>

**`FALLBACK_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:9` · constant · ×5 files · ×6 uses

```ts
export const FALLBACK_ASPECT
```

Height / width of an image or PDF until its real aspect is measured.

<a id="interface-canvasEntityId"></a>

**`canvasEntityId`** · `src/frontend/lib/domain/canvasDocument.ts:150-152` · function · ×4 files · ×6 uses

```ts
export function canvasEntityId(): string
```

<a id="interface-parseCanvasDoc"></a>

**`parseCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:218-228` · function · ×4 files · ×4 uses

```ts
export function parseCanvasDoc(text: string): CanvasDocument
```

Reads a saved canvas, adding missing stroke ids and note sizes; blank text is a new, empty one. Throws for anything else
that is no version 1 canvas, and for one of the earliest shape.

<a id="interface-A4_ASPECT"></a>

**`A4_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:7` · constant · ×3 files · ×3 uses

```ts
export const A4_ASPECT
```

<a id="interface-CanvasMutation"></a>

**`CanvasMutation`** · `src/frontend/lib/domain/canvasDocument.ts:108-114` · interface · ×3 files · ×8 uses

```ts
export interface CanvasMutation
```

One canvas change: upsert sets `value` on entity `id`, delete omits it.

<a id="interface-emptyCanvasDoc"></a>

**`emptyCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:146-148` · function · ×3 files · ×3 uses

```ts
export function emptyCanvasDoc(): CanvasDocument
```

<a id="interface-A4_WIDTH"></a>

**`A4_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:6` · constant · ×2 files · ×2 uses

```ts
export const A4_WIDTH
```

<a id="interface-AttachmentKind"></a>

**`AttachmentKind`** · `src/frontend/lib/domain/canvasDocument.ts:59` · type · ×2 files · ×3 uses

```ts
export type AttachmentKind
```

<a id="interface-AttachmentPatch"></a>

**`AttachmentPatch`** · `src/frontend/lib/domain/canvasDocument.ts:61` · type · ×2 files · ×3 uses

```ts
export type AttachmentPatch
```

<a id="interface-CANVAS_ASPECT"></a>

**`CANVAS_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:11` · constant · ×2 files · ×3 uses

```ts
export const CANVAS_ASPECT
```

Height / width of a nested canvas window.

<a id="interface-CANVAS_COLLECTIONS"></a>

**`CANVAS_COLLECTIONS`** · `src/frontend/lib/domain/canvasDocument.ts:87` · constant · ×2 files · ×2 uses

```ts
export const CANVAS_COLLECTIONS
```

The document's entity arrays, in the order mutations are derived in.

<a id="interface-CanvasAcceptedBatch"></a>

**`CanvasAcceptedBatch`** · `src/frontend/lib/domain/canvasDocument.ts:116-120` · interface · ×2 files · ×6 uses

```ts
export interface CanvasAcceptedBatch
```

<a id="interface-CanvasText"></a>

**`CanvasText`** · `src/frontend/lib/domain/canvasDocument.ts:64-73` · interface · ×2 files · ×3 uses

```ts
export interface CanvasText
```

A note in a resizable box, part of the export.

<a id="interface-NestedCanvasAttachment"></a>

**`NestedCanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:40-44` · type · ×2 files · ×3 uses

```ts
export type NestedCanvasAttachment
```

<a id="interface-applyCanvasMutations"></a>

**`applyCanvasMutations`** · `src/frontend/lib/domain/canvasDocument.ts:128-144` · function · ×2 files · ×4 uses

```ts
export function applyCanvasMutations(document: CanvasDocument, mutations: CanvasMutation[]): CanvasDocument
```

Copy of `document` with the upserts and deletes applied in order; unaffected collections stay the same arrays.

<a id="interface-COLLECTION_KIND"></a>

**`COLLECTION_KIND`** · `src/frontend/lib/domain/canvasDocument.ts:100-105` · constant · ×1 files · ×1 uses

```ts
export const COLLECTION_KIND: Record<CanvasCollection, CanvasEntityKind>
```

<a id="interface-CanvasSnapshot"></a>

**`CanvasSnapshot`** · `src/frontend/lib/domain/canvasDocument.ts:122-125` · interface · ×1 files · ×2 uses

```ts
export interface CanvasSnapshot
```

<a id="interface-TEXT_DEFAULT_HEIGHT"></a>

**`TEXT_DEFAULT_HEIGHT`** · `src/frontend/lib/domain/canvasDocument.ts:13` · constant · ×1 files · ×2 uses

```ts
export const TEXT_DEFAULT_HEIGHT
```

<a id="interface-TEXT_DEFAULT_WIDTH"></a>

**`TEXT_DEFAULT_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:12` · constant · ×1 files · ×3 uses

```ts
export const TEXT_DEFAULT_WIDTH
```

<a id="interface-diffEntities"></a>

**`diffEntities`** · `src/frontend/lib/domain/canvasDocument.ts:259-276` · function · ×1 files · ×1 uses

```ts
export function diffEntities<T extends { id: string }>(
  before: readonly T[],
  after: readonly T[],
  same: (a: T, b: T) => boolean = jsonEqual,
): EntityChange<T>[]
```

The entities that differ between two lists, ignoring those `same` calls equal. Changed and new ones come first in
`after` order, deleted ones follow in `before` order.

<a id="interface-historyChanges"></a>

**`historyChanges`** · `src/frontend/lib/domain/canvasDocument.ts:292-299` · function · ×1 files · ×2 uses

```ts
export function historyChanges(before: CanvasDocument, after: CanvasDocument): CanvasHistoryChange[]
```

<a id="interface-jsonEqual"></a>

**`jsonEqual`** · `src/frontend/lib/domain/canvasDocument.ts:243-253` · function · ×1 files · ×7 uses

```ts
export function jsonEqual(a: unknown, b: unknown): boolean
```

Whether two values are the same JSON. Key order does not count: the server returns stored entities with reordered keys.

<a id="interface-omitKey"></a>

**`omitKey`** · `src/frontend/lib/domain/canvasDocument.ts:174-176` · function · ×1 files · ×1 uses

```ts
export function omitKey<T extends object>(value: T, key: string): T
```

Copy of `value` without `key`; the type stays that of `value`.

<a id="interface-restoreHistory"></a>

**`restoreHistory`** · `src/frontend/lib/domain/canvasDocument.ts:305-339` · function · ×1 files · ×2 uses

```ts
export function restoreHistory(doc: CanvasDocument, changes: CanvasHistoryChange[], direction: "undo" | "redo"): CanvasDocument
```

Undoes or redoes a recorded delta on the live document. A change whose entity was edited since is skipped; removed
entities return at their recorded index.

<a id="interface-serializeCanvasDoc"></a>

**`serializeCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:230-232` · function · ×1 files · ×1 uses

```ts
export function serializeCanvasDoc(doc: CanvasDocument): string
```

<a id="interface-ArchitectureAttachment"></a>

**`ArchitectureAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:46-50` · type · ×0 files · ×0 uses

```ts
export type ArchitectureAttachment
```

<a id="interface-CanvasCollection"></a>

**`CanvasCollection`** · `src/frontend/lib/domain/canvasDocument.ts:88` · type · ×0 files · ×0 uses

```ts
export type CanvasCollection
```

<a id="interface-DocumentAttachment"></a>

**`DocumentAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:52-55` · type · ×0 files · ×0 uses

```ts
export type DocumentAttachment
```

<a id="interface-KIND_COLLECTION"></a>

**`KIND_COLLECTION`** · `src/frontend/lib/domain/canvasDocument.ts:93-98` · constant · ×0 files · ×0 uses

```ts
export const KIND_COLLECTION: Record<CanvasEntityKind, CanvasCollection>
```

<a id="interface-PdfAttachment"></a>

**`PdfAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:34-38` · type · ×0 files · ×0 uses

```ts
export type PdfAttachment
```
