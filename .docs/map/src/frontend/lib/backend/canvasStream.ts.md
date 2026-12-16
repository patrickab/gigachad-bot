# `src/frontend/lib/backend/canvasStream.ts`

?

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imports

- [`src/frontend/lib/backend/api/canvases.ts`](api/canvases.ts.md)
- [`src/frontend/lib/backend/urls.ts`](urls.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/useCollaborativeCanvas.ts`](../../features/editor/canvas/useCollaborativeCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`subscribeToCanvasMutationBatches`](#interface-subscribeToCanvasMutationBatches) | function | ×1 | ×1 | Subscribe to one canvas's gapless batch feed. Every (re)connect resumes after `sinceRevision()`, so a dropped… | `src/frontend/lib/backend/canvasStream.ts:14-44` |

<a id="interface-subscribeToCanvasMutationBatches"></a>

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/backend/canvasStream.ts:14-44` · function · ×1 files · ×1 uses

```ts
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: () => number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onError: () => void,
  onOpen: () => void,
): () => void
```

Subscribe to one canvas's gapless batch feed. Every (re)connect resumes after
`sinceRevision()`, so a dropped connection never replays or skips batches.
