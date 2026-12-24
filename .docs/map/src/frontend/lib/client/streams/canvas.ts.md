# `src/frontend/lib/client/streams/canvas.ts`

Streams the accepted edits of one canvas to its editor, without gaps after a reconnect.

Consumes:
- The canvas's server-sent event route, for its owner or a share link
- The revision of the snapshot the caller loaded

Provides:
- Every edit batch after that revision once, and the stream's connection state

Invariants:
- The caller has to pass the revision of the snapshot it shows, or edits are missed or replayed

Facts:
- There is no resync signal, because the server never prunes revisions
- Each subscription opens its own connection; subscribers to one canvas do not share it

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
| [`subscribeToCanvasMutationBatches`](#interface-subscribeToCanvasMutationBatches) | function | ×2 | ×2 | Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision). `onConnectionState`… | `src/frontend/lib/client/streams/canvas.ts:32-53` |

<a id="interface-subscribeToCanvasMutationBatches"></a>

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/streams/canvas.ts:32-53` · function · ×2 files · ×2 uses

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
