// The canvas mutation stream (SSE `<canvas endpoint>/stream`): accepted mutation batches after a known revision.
// - Built on the shared stream core (`connection.ts`): backoff, resume, close on the last unsubscribe and connection state
// - Every (re)connect resumes after the last delivered revision (`?sinceRevision=`), starting from the caller's snapshot
// - The core drops batches at or below the delivered revision, so a replay never reaches a subscriber twice
// - Never resyncs: the server never prunes revisions
import type { CanvasAcceptedBatch } from "@/lib/domain/canvasDocument"
import type { CanvasEndpoint } from "../api/canvases"
import { canvasMutationStreamUrl } from "../urls"
import { createReconnectingStream, type ConnectionState, type StreamLink, type StreamTransport } from "./connection"

const RECONNECT_BACKOFF = { initialMs: 250, maxMs: 5_000 }

function openCanvasMutationStream(
  endpoint: CanvasEndpoint,
  revision: number,
  link: StreamLink<CanvasAcceptedBatch, number>,
): StreamTransport {
  const source = new EventSource(canvasMutationStreamUrl(endpoint, revision))
  source.onopen = () => link.opened()
  source.addEventListener("batch", (message) => {
    const batch = JSON.parse((message as MessageEvent<string>).data) as CanvasAcceptedBatch
    link.deliver(batch, batch.revision)
  })
  source.onerror = () => link.dropped()
  return { close: () => source.close() }
}

/**
 * Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision).
 * `onConnectionState` receives every change of this stream's connection state. Returns the unsubscribe.
 */
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onConnectionState: (state: ConnectionState) => void,
): () => void {
  const stream = createReconnectingStream<CanvasAcceptedBatch, number>({
    connect(cursor, link) {
      // The first connection starts at the snapshot, so the core drops replayed batches it already holds.
      if (cursor === null) link.advance(sinceRevision)
      return openCanvasMutationStream(endpoint, cursor ?? sinceRevision, link)
    },
    isAfter: (revision, previous) => revision > previous,
    backoff: RECONNECT_BACKOFF,
  })
  const stopState = stream.subscribeState(onConnectionState)
  const unsubscribe = stream.subscribe({ onFrame: onBatch })
  return () => {
    unsubscribe()
    stopState()
  }
}
