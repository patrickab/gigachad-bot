# `src/frontend/lib/backend/api/canvases.ts`

Canvas snapshot and mutation routes.

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)
- [`src/frontend/lib/backend/api/shareLinks.ts`](shareLinks.ts.md)
- [`src/frontend/lib/backend/canvasStream.ts`](../canvasStream.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasEndpoint`](#interface-CanvasEndpoint) | type | ×5 | ×9 | API path of one canvas's snapshot, `/mutations` and `/stream` routes: the owner's by key, or a share link's. | `src/frontend/lib/backend/api/canvases.ts:13` |
| [`canvasEndpoint`](#interface-canvasEndpoint) | function | ×3 | ×3 |  | `src/frontend/lib/backend/api/canvases.ts:15-17` |
| [`loadCanvasSnapshot`](#interface-loadCanvasSnapshot) | function | ×1 | ×1 | Canvas snapshots carry their durable mutation revision for gapless stream resume. | `src/frontend/lib/backend/api/canvases.ts:20-22` |
| [`openPdfAnnotations`](#interface-openPdfAnnotations) | function | ×1 | ×1 | Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. | `src/frontend/lib/backend/api/canvases.ts:7-10` |
| [`submitCanvasMutations`](#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/backend/api/canvases.ts:25-27` |

<a id="interface-CanvasEndpoint"></a>

**`CanvasEndpoint`** · `src/frontend/lib/backend/api/canvases.ts:13` · type · ×5 files · ×9 uses

```ts
export type CanvasEndpoint
```

API path of one canvas's snapshot, `/mutations` and `/stream` routes: the owner's by key, or a share link's.

<a id="interface-canvasEndpoint"></a>

**`canvasEndpoint`** · `src/frontend/lib/backend/api/canvases.ts:15-17` · function · ×3 files · ×3 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

<a id="interface-loadCanvasSnapshot"></a>

**`loadCanvasSnapshot`** · `src/frontend/lib/backend/api/canvases.ts:20-22` · function · ×1 files · ×1 uses

```ts
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot>
```

Canvas snapshots carry their durable mutation revision for gapless stream resume.

<a id="interface-openPdfAnnotations"></a>

**`openPdfAnnotations`** · `src/frontend/lib/backend/api/canvases.ts:7-10` · function · ×1 files · ×1 uses

```ts
export async function openPdfAnnotations(path: string): Promise<string>
```

Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use.

<a id="interface-submitCanvasMutations"></a>

**`submitCanvasMutations`** · `src/frontend/lib/backend/api/canvases.ts:25-27` · function · ×1 files · ×1 uses

```ts
export async function submitCanvasMutations(endpoint: CanvasEndpoint, mutations: CanvasMutation[]): Promise<{ revision: number }>
```

Resolves with the revision holding these mutations; the stream delivers their content.
