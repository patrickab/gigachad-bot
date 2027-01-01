# `src/frontend/lib/domain/canvasBounds.ts`

The space that canvas content takes, in canvas units.

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/canvasAttachments.ts`](canvasAttachments.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](canvasDocument.ts.md)
- [`src/frontend/lib/drawing.ts`](../drawing.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx`](../../features/editor/canvas/camera/CanvasMinimap.tsx.md)
- [`src/frontend/features/editor/canvas/ink/CanvasStrokeLayer.tsx`](../../features/editor/canvas/ink/CanvasStrokeLayer.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../features/mobile/canvas/CanvasViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`contentBounds`](#interface-contentBounds) | function | ×3 | ×3 | Null for an empty canvas. `ink` takes bounds of its strokes that are already known. | `src/frontend/lib/domain/canvasBounds.ts:40-50` |
| [`attachmentHeight`](#interface-attachmentHeight) | function | ×2 | ×2 |  | `src/frontend/lib/domain/canvasBounds.ts:11-15` |
| [`inkBounds`](#interface-inkBounds) | function | ×2 | ×2 |  | `src/frontend/lib/domain/canvasBounds.ts:17-23` |
| [`frameHeight`](#interface-frameHeight) | function | ×1 | ×1 | Image frames store no height: their bounds assume the fallback aspect | `src/frontend/lib/domain/canvasBounds.ts:7-9` |
| [`inkAndNotesInView`](#interface-inkAndNotesInView) | function | ×1 | ×1 | The strokes and text notes of `document` that `view` shows any part of. | `src/frontend/lib/domain/canvasBounds.ts:26-37` |

<a id="interface-contentBounds"></a>

**`contentBounds`** · `src/frontend/lib/domain/canvasBounds.ts:40-50` · function · ×3 files · ×3 uses

```ts
export function contentBounds(document: CanvasDocument, ink = inkBounds(document.strokes)): Bounds | null
```

Null for an empty canvas. `ink` takes bounds of its strokes that are already known.

<a id="interface-attachmentHeight"></a>

**`attachmentHeight`** · `src/frontend/lib/domain/canvasBounds.ts:11-15` · function · ×2 files · ×2 uses

```ts
export function attachmentHeight(attachment: CanvasAttachment): number
```

<a id="interface-inkBounds"></a>

**`inkBounds`** · `src/frontend/lib/domain/canvasBounds.ts:17-23` · function · ×2 files · ×2 uses

```ts
export function inkBounds(strokes: readonly StrokeData[]): Bounds | null
```

<a id="interface-frameHeight"></a>

**`frameHeight`** · `src/frontend/lib/domain/canvasBounds.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function frameHeight(frame: CanvasFrame): number
```

Image frames store no height: their bounds assume the fallback aspect

<a id="interface-inkAndNotesInView"></a>

**`inkAndNotesInView`** · `src/frontend/lib/domain/canvasBounds.ts:26-37` · function · ×1 files · ×1 uses

```ts
export function inkAndNotesInView({ strokes, texts }: CanvasDocument, view: Bounds): Pick<CanvasDocument, "strokes" | "texts">
```

The strokes and text notes of `document` that `view` shows any part of.
