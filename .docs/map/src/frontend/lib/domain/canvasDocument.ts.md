# `src/frontend/lib/domain/canvasDocument.ts`

?

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/edgeRouting.ts`](edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](../../features/editor/canvas/CanvasDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](../../features/editor/canvas/CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](../../features/editor/canvas/CanvasWorkspace.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](../../features/editor/canvas/FileCanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../../features/editor/canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](../../features/editor/canvas/attachments/CanvasFrameView.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasAttachments.ts`](../../features/editor/canvas/attachments/useCanvasAttachments.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasInsert.ts`](../../features/editor/canvas/attachments/useCanvasInsert.ts.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](../../features/editor/canvas/attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/canvas/exportCanvasPdf.ts`](../../features/editor/canvas/exportCanvasPdf.ts.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](../../features/editor/canvas/ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/ink/useInkSurface.ts`](../../features/editor/canvas/ink/useInkSurface.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasDrag.ts`](../../features/editor/canvas/selection/useCanvasDrag.ts.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](../../features/editor/canvas/selection/useCanvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasHistory.ts`](../../features/editor/canvas/useCanvasHistory.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasTextNotes.ts`](../../features/editor/canvas/useCanvasTextNotes.ts.md)
- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](../../features/editor/canvas/useCollaborativeCanvas.ts.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/pdfInk.ts`](../../features/editor/pdf/pdfInk.ts.md)
- [`src/frontend/lib/backend/api/canvases.ts`](../backend/api/canvases.ts.md)
- [`src/frontend/lib/backend/canvasStream.ts`](../backend/canvasStream.ts.md)
- [`src/frontend/lib/domain/canvasAttachments.ts`](canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasRender.ts`](canvasRender.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasDocument`](#interface-CanvasDocument) | interface | ×15 | ×43 |  | `src/frontend/lib/domain/canvasDocument.ts:74-81` |
| [`emptyCanvasDoc`](#interface-emptyCanvasDoc) | function | ×5 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:127-129` |
| [`CanvasAttachment`](#interface-CanvasAttachment) | type | ×4 | ×7 |  | `src/frontend/lib/domain/canvasDocument.ts:57` |
| [`canvasEntityId`](#interface-canvasEntityId) | function | ×4 | ×6 |  | `src/frontend/lib/domain/canvasDocument.ts:131-133` |
| [`CanvasFrame`](#interface-CanvasFrame) | interface | ×3 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:16-23` |
| [`FALLBACK_ASPECT`](#interface-FALLBACK_ASPECT) | constant | ×3 | ×4 |  | `src/frontend/lib/domain/canvasDocument.ts:6` |
| [`parseCanvasDoc`](#interface-parseCanvasDoc) | function | ×3 | ×3 | Parse and migrate a saved canvas, returning an empty document for invalid JSON or unknown versions. | `src/frontend/lib/domain/canvasDocument.ts:194-200` |
| [`A4_ASPECT`](#interface-A4_ASPECT) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:5` |
| [`A4_WIDTH`](#interface-A4_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:4` |
| [`AttachmentPatch`](#interface-AttachmentPatch) | type | ×2 | ×3 | Fields a placed attachment window may change. | `src/frontend/lib/domain/canvasDocument.ts:61` |
| [`CANVAS_ASPECT`](#interface-CANVAS_ASPECT) | constant | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:7` |
| [`CanvasAcceptedBatch`](#interface-CanvasAcceptedBatch) | interface | ×2 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:115-119` |
| [`CanvasMutation`](#interface-CanvasMutation) | interface | ×2 | ×8 | One canvas change: upsert sets `value` on entity `id`, delete omits it. | `src/frontend/lib/domain/canvasDocument.ts:107-113` |
| [`NestedCanvasAttachment`](#interface-NestedCanvasAttachment) | type | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:40-44` |
| [`serializeCanvasDoc`](#interface-serializeCanvasDoc) | function | ×2 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:202-204` |
| [`AttachmentKind`](#interface-AttachmentKind) | type | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:58` |
| [`CANVAS_COLLECTIONS`](#interface-CANVAS_COLLECTIONS) | constant | ×1 | ×1 | The document's id-keyed entity arrays. Order is the order mutations are derived in. | `src/frontend/lib/domain/canvasDocument.ts:86` |
| [`COLLECTION_KIND`](#interface-COLLECTION_KIND) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:99-104` |
| [`CanvasCollection`](#interface-CanvasCollection) | type | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:87` |
| [`CanvasSnapshot`](#interface-CanvasSnapshot) | interface | ×1 | ×2 | A canonical materialized canvas: every entity carries a stable `id`. | `src/frontend/lib/domain/canvasDocument.ts:122-125` |
| [`CanvasText`](#interface-CanvasText) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:63-72` |
| [`KIND_COLLECTION`](#interface-KIND_COLLECTION) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/canvasDocument.ts:92-97` |
| [`TEXT_DEFAULT_HEIGHT`](#interface-TEXT_DEFAULT_HEIGHT) | constant | ×1 | ×2 |  | `src/frontend/lib/domain/canvasDocument.ts:9` |
| [`TEXT_DEFAULT_WIDTH`](#interface-TEXT_DEFAULT_WIDTH) | constant | ×1 | ×3 |  | `src/frontend/lib/domain/canvasDocument.ts:8` |
| [`diffEntities`](#interface-diffEntities) | function | ×1 | ×1 | Per-entity delta between two id-keyed lists. Unchanged references and entities `same` calls equal are ignored. Upserts… | `src/frontend/lib/domain/canvasDocument.ts:222-239` |
| [`historyChanges`](#interface-historyChanges) | function | ×1 | ×1 | Per-entity delta between two docs, matched by id. | `src/frontend/lib/domain/canvasDocument.ts:258-265` |
| [`omitKey`](#interface-omitKey) | function | ×1 | ×1 | Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field. | `src/frontend/lib/domain/canvasDocument.ts:159-161` |
| [`restoreHistory`](#interface-restoreHistory) | function | ×1 | ×1 | Replay a recorded delta onto the live doc. A change is skipped when its entity was edited since (no longer equals the… | `src/frontend/lib/domain/canvasDocument.ts:271-305` |
| [`ArchitectureAttachment`](#interface-ArchitectureAttachment) | type | ×0 | ×0 |  | `src/frontend/lib/domain/canvasDocument.ts:46-50` |
| [`DocumentAttachment`](#interface-DocumentAttachment) | type | ×0 | ×0 |  | `src/frontend/lib/domain/canvasDocument.ts:52-55` |
| [`PdfAttachment`](#interface-PdfAttachment) | type | ×0 | ×0 |  | `src/frontend/lib/domain/canvasDocument.ts:34-38` |

<a id="interface-CanvasDocument"></a>

**`CanvasDocument`** · `src/frontend/lib/domain/canvasDocument.ts:74-81` · interface · ×15 files · ×43 uses

```ts
export interface CanvasDocument
```

<a id="interface-emptyCanvasDoc"></a>

**`emptyCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:127-129` · function · ×5 files · ×6 uses

```ts
export function emptyCanvasDoc(): CanvasDocument
```

<a id="interface-CanvasAttachment"></a>

**`CanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:57` · type · ×4 files · ×7 uses

```ts
export type CanvasAttachment
```

<a id="interface-canvasEntityId"></a>

**`canvasEntityId`** · `src/frontend/lib/domain/canvasDocument.ts:131-133` · function · ×4 files · ×6 uses

```ts
export function canvasEntityId(): string
```

<a id="interface-CanvasFrame"></a>

**`CanvasFrame`** · `src/frontend/lib/domain/canvasDocument.ts:16-23` · interface · ×3 files · ×3 uses

```ts
export interface CanvasFrame
```

<a id="interface-FALLBACK_ASPECT"></a>

**`FALLBACK_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:6` · constant · ×3 files · ×4 uses

```ts
export const FALLBACK_ASPECT
```

<a id="interface-parseCanvasDoc"></a>

**`parseCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:194-200` · function · ×3 files · ×3 uses

```ts
export function parseCanvasDoc(text: string): CanvasDocument
```

Parse and migrate a saved canvas, returning an empty document for invalid JSON or unknown versions.

<a id="interface-A4_ASPECT"></a>

**`A4_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:5` · constant · ×2 files · ×2 uses

```ts
export const A4_ASPECT
```

<a id="interface-A4_WIDTH"></a>

**`A4_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:4` · constant · ×2 files · ×2 uses

```ts
export const A4_WIDTH
```

<a id="interface-AttachmentPatch"></a>

**`AttachmentPatch`** · `src/frontend/lib/domain/canvasDocument.ts:61` · type · ×2 files · ×3 uses

```ts
export type AttachmentPatch
```

Fields a placed attachment window may change.

<a id="interface-CANVAS_ASPECT"></a>

**`CANVAS_ASPECT`** · `src/frontend/lib/domain/canvasDocument.ts:7` · constant · ×2 files · ×3 uses

```ts
export const CANVAS_ASPECT
```

<a id="interface-CanvasAcceptedBatch"></a>

**`CanvasAcceptedBatch`** · `src/frontend/lib/domain/canvasDocument.ts:115-119` · interface · ×2 files · ×2 uses

```ts
export interface CanvasAcceptedBatch
```

<a id="interface-CanvasMutation"></a>

**`CanvasMutation`** · `src/frontend/lib/domain/canvasDocument.ts:107-113` · interface · ×2 files · ×8 uses

```ts
export interface CanvasMutation
```

One canvas change: upsert sets `value` on entity `id`, delete omits it.

<a id="interface-NestedCanvasAttachment"></a>

**`NestedCanvasAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:40-44` · type · ×2 files · ×3 uses

```ts
export type NestedCanvasAttachment
```

<a id="interface-serializeCanvasDoc"></a>

**`serializeCanvasDoc`** · `src/frontend/lib/domain/canvasDocument.ts:202-204` · function · ×2 files · ×3 uses

```ts
export function serializeCanvasDoc(doc: CanvasDocument): string
```

<a id="interface-AttachmentKind"></a>

**`AttachmentKind`** · `src/frontend/lib/domain/canvasDocument.ts:58` · type · ×1 files · ×1 uses

```ts
export type AttachmentKind
```

<a id="interface-CANVAS_COLLECTIONS"></a>

**`CANVAS_COLLECTIONS`** · `src/frontend/lib/domain/canvasDocument.ts:86` · constant · ×1 files · ×1 uses

```ts
export const CANVAS_COLLECTIONS
```

The document's id-keyed entity arrays. Order is the order mutations are derived in.

<a id="interface-COLLECTION_KIND"></a>

**`COLLECTION_KIND`** · `src/frontend/lib/domain/canvasDocument.ts:99-104` · constant · ×1 files · ×1 uses

```ts
export const COLLECTION_KIND: Record<CanvasCollection, CanvasEntityKind>
```

<a id="interface-CanvasCollection"></a>

**`CanvasCollection`** · `src/frontend/lib/domain/canvasDocument.ts:87` · type · ×1 files · ×1 uses

```ts
export type CanvasCollection
```

<a id="interface-CanvasSnapshot"></a>

**`CanvasSnapshot`** · `src/frontend/lib/domain/canvasDocument.ts:122-125` · interface · ×1 files · ×2 uses

```ts
export interface CanvasSnapshot
```

A canonical materialized canvas: every entity carries a stable `id`.

<a id="interface-CanvasText"></a>

**`CanvasText`** · `src/frontend/lib/domain/canvasDocument.ts:63-72` · interface · ×1 files · ×2 uses

```ts
export interface CanvasText
```

<a id="interface-KIND_COLLECTION"></a>

**`KIND_COLLECTION`** · `src/frontend/lib/domain/canvasDocument.ts:92-97` · constant · ×1 files · ×1 uses

```ts
export const KIND_COLLECTION: Record<CanvasEntityKind, CanvasCollection>
```

<a id="interface-TEXT_DEFAULT_HEIGHT"></a>

**`TEXT_DEFAULT_HEIGHT`** · `src/frontend/lib/domain/canvasDocument.ts:9` · constant · ×1 files · ×2 uses

```ts
export const TEXT_DEFAULT_HEIGHT
```

<a id="interface-TEXT_DEFAULT_WIDTH"></a>

**`TEXT_DEFAULT_WIDTH`** · `src/frontend/lib/domain/canvasDocument.ts:8` · constant · ×1 files · ×3 uses

```ts
export const TEXT_DEFAULT_WIDTH
```

<a id="interface-diffEntities"></a>

**`diffEntities`** · `src/frontend/lib/domain/canvasDocument.ts:222-239` · function · ×1 files · ×1 uses

```ts
export function diffEntities<T extends { id: string }>(
  before: readonly T[],
  after: readonly T[],
  same: (a: T, b: T) => boolean = jsonEqual,
): EntityChange<T>[]
```

Per-entity delta between two id-keyed lists. Unchanged references and entities `same` calls equal are ignored.
Upserts and new entities come first in `after` order, deletions follow in `before` order.

<a id="interface-historyChanges"></a>

**`historyChanges`** · `src/frontend/lib/domain/canvasDocument.ts:258-265` · function · ×1 files · ×1 uses

```ts
export function historyChanges(before: CanvasDocument, after: CanvasDocument): CanvasHistoryChange[]
```

Per-entity delta between two docs, matched by id.

<a id="interface-omitKey"></a>

**`omitKey`** · `src/frontend/lib/domain/canvasDocument.ts:159-161` · function · ×1 files · ×1 uses

```ts
export function omitKey<T extends object>(value: T, key: string): T
```

Copy of `value` without `key`; the type stays that of `value` since the key may be a legacy field.

<a id="interface-restoreHistory"></a>

**`restoreHistory`** · `src/frontend/lib/domain/canvasDocument.ts:271-305` · function · ×1 files · ×1 uses

```ts
export function restoreHistory(doc: CanvasDocument, changes: CanvasHistoryChange[], direction: "undo" | "redo"): CanvasDocument
```

Replay a recorded delta onto the live doc. A change is skipped when its entity was edited since
(no longer equals the expected state), and removed entities return at their recorded index.

<a id="interface-ArchitectureAttachment"></a>

**`ArchitectureAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:46-50` · type · ×0 files · ×0 uses

```ts
export type ArchitectureAttachment
```

<a id="interface-DocumentAttachment"></a>

**`DocumentAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:52-55` · type · ×0 files · ×0 uses

```ts
export type DocumentAttachment
```

<a id="interface-PdfAttachment"></a>

**`PdfAttachment`** · `src/frontend/lib/domain/canvasDocument.ts:34-38` · type · ×0 files · ×0 uses

```ts
export type PdfAttachment
```
