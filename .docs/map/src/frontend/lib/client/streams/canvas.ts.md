# `src/frontend/lib/client/streams/canvas.ts`

The canvas mutation stream (SSE `<canvas endpoint>/stream`): accepted mutation batches after a known revision.

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/api/canvases.ts`](../api/canvases.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`subscribeToCanvasMutationBatches`](#interface-subscribeToCanvasMutationBatches) | function | ×1 | ×1 | Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision). `onConnectionState`… | `src/frontend/lib/client/streams/canvas.ts:32-53` |

<a id="interface-subscribeToCanvasMutationBatches"></a>

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/streams/canvas.ts:32-53` · function · ×1 files · ×1 uses

```ts
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onConnectionState: (state: ConnectionState) => void,
): () => void
```

Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision).
`onConnectionState` receives every change of this stream's connection state. Returns the unsubscribe.
