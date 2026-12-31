# `src/frontend/lib/client/api/canvases.ts`

Backend calls that load a drawing canvas, submit its edits and find a PDF's annotation canvas.

A canvas is reached either by its owner's key or through a share link's secret. Both kinds of address go through the same calls, so the editor works unchanged on a shared canvas.

Consumes:
- The owner's canvas routes and the share link's canvas routes, which take and answer the same schemas

Provides:
- A snapshot with its durable revision, from which the canvas feed resumes without a gap
- An encoded endpoint path for a canvas key

Invariants:
- An endpoint is already encoded and is sent as is: running it through the client's path serializer would encode a key's slashes

Facts:
- Submitting edits answers only the revision; the edits' content arrives through the canvas feed
- The canvas feed decodes an owner's endpoint back to the key, so `canvasEndpoint`'s `/canvases/<encoded key>` shape is relied on
- A PDF's annotation canvas is shared by every copy with the same bytes and is created on first use
- Snapshots are cast to the domain type, the schema types canvas entities loosely

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)
- [`src/frontend/lib/client/api/shareLinks.ts`](shareLinks.ts.md)
- [`src/frontend/lib/client/streams/canvas.ts`](../streams/canvas.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasEndpoint`](#interface-CanvasEndpoint) | type | ×5 | ×11 | The encoded API path of one canvas, as its owner or a share link reaches it. | `src/frontend/lib/client/api/canvases.ts:13` |
| [`canvasEndpoint`](#interface-canvasEndpoint) | function | ×5 | ×5 |  | `src/frontend/lib/client/api/canvases.ts:15-17` |
| [`loadCanvasSnapshot`](#interface-loadCanvasSnapshot) | function | ×2 | ×2 | The canvas and its `revision`, from which the change stream can go on without a gap. | `src/frontend/lib/client/api/canvases.ts:41-46` |
| [`openPdfAnnotations`](#interface-openPdfAnnotations) | function | ×1 | ×1 | Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use. | `src/frontend/lib/client/api/canvases.ts:7-10` |
| [`submitCanvasMutations`](#interface-submitCanvasMutations) | function | ×1 | ×1 | Resolves with the revision holding these mutations; the stream delivers their content. | `src/frontend/lib/client/api/canvases.ts:49-51` |

<a id="interface-CanvasEndpoint"></a>

**`CanvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:13` · type · ×5 files · ×11 uses

```ts
export type CanvasEndpoint
```

The encoded API path of one canvas, as its owner or a share link reaches it.

<a id="interface-canvasEndpoint"></a>

**`canvasEndpoint`** · `src/frontend/lib/client/api/canvases.ts:15-17` · function · ×5 files · ×5 uses

```ts
export function canvasEndpoint(canvasKey: string): CanvasEndpoint
```

<a id="interface-loadCanvasSnapshot"></a>

**`loadCanvasSnapshot`** · `src/frontend/lib/client/api/canvases.ts:41-46` · function · ×2 files · ×2 uses

```ts
export async function loadCanvasSnapshot(endpoint: CanvasEndpoint): Promise<CanvasSnapshot>
```

The canvas and its `revision`, from which the change stream can go on without a gap.

<a id="interface-openPdfAnnotations"></a>

**`openPdfAnnotations`** · `src/frontend/lib/client/api/canvases.ts:7-10` · function · ×1 files · ×1 uses

```ts
export async function openPdfAnnotations(path: string): Promise<string>
```

Annotation canvas key of a PDF, shared by every copy with the same bytes. Creates the empty canvas on first use.

<a id="interface-submitCanvasMutations"></a>

**`submitCanvasMutations`** · `src/frontend/lib/client/api/canvases.ts:49-51` · function · ×1 files · ×1 uses

```ts
export async function submitCanvasMutations(endpoint: CanvasEndpoint, mutations: CanvasMutation[]): Promise<{ revision: number }>
```

Resolves with the revision holding these mutations; the stream delivers their content.
