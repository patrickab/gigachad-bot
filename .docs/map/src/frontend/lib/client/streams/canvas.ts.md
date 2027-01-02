# `src/frontend/lib/client/streams/canvas.ts`

Streams the accepted edits of canvases to their editors, without gaps after a reconnect.

An owner's canvases share one WebSocket per page, so open canvases do not use up the browser's connections per host. A share link's guest follows its canvas by server-sent events.

Consumes:
- The backend's canvas socket and its heartbeat, and a share link's canvas stream route
- The revision of the snapshot the caller loaded

Provides:
- Every edit batch after that revision once, and the subscription's connection state
- One `onResync` call when the server's log no longer reaches the revision; the subscription is over by then

Invariants:
- The caller has to pass the revision of the snapshot it shows, or edits are missed or replayed
- After `onResync` the caller loads the snapshot again and subscribes anew, or it gets no more edits

State:
- The socket and its channels by id, module-wide; the socket closes with the last channel

Facts:
- Each subscription is its own stream of the shared core, also two to one canvas; on the socket it is a channel
- An `error` frame drops its channel, which subscribes again from its last revision under a new id with backoff
- A closed or silent socket is closed and every channel on it is dropped: a channel left on it would keep the dead socket in use for the others' reconnects
- Every frame on the socket, the heartbeat included, counts as a sign of life for all its channels

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imports

- [`src/frontend/lib/client/api/canvases.ts`](../api/canvases.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](connection.ts.md)
- [`src/frontend/lib/client/streams/transports.ts`](transports.ts.md)
- [`src/frontend/lib/client/urls.ts`](../urls.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../domain/canvasDocument.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`subscribeToCanvasMutationBatches`](#interface-subscribeToCanvasMutationBatches) | function | ×1 | ×1 | Receive every batch of a canvas after `sinceRevision` (the snapshot's revision) once and in order. Returns the… | `src/frontend/lib/client/streams/canvas.ts:117-146` |

<a id="interface-subscribeToCanvasMutationBatches"></a>

**`subscribeToCanvasMutationBatches`** · `src/frontend/lib/client/streams/canvas.ts:117-146` · function · ×1 files · ×1 uses

```ts
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onConnectionState: (state: ConnectionState) => void,
  onResync: () => void,
): () => void
```

Receive every batch of a canvas after `sinceRevision` (the snapshot's revision) once and in order. Returns the unsubscribe.
`onResync` says that the server no longer holds those batches and that this subscription ended: load the snapshot again
and subscribe from its revision.
