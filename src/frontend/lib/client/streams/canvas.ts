// Follows the accepted edits of a canvas from a known revision on. An owner's canvases share one WebSocket, a share link's
// guest follows by SSE.
import type { CanvasAcceptedBatch } from "@/lib/domain/canvasDocument"
import type { CanvasEndpoint } from "../api/canvases"
import { canvasMutationStreamUrl, canvasSocketUrl } from "../urls"
import { createReconnectingStream, HEARTBEAT_TYPE, type ConnectionState, type StreamLink, type StreamTransport } from "./connection"
import { openEventSource, openWebSocket } from "./transports"

const RECONNECT_BACKOFF = { initialMs: 250, maxMs: 5_000 }
const OWNED_CANVAS_PREFIX = "/canvases/"

type CanvasLink = StreamLink<CanvasAcceptedBatch, number>

type CanvasServerFrame =
  | { type: "subscribed"; id: number }
  | { type: "batch"; id: number; batch: CanvasAcceptedBatch }
  | { type: "error"; id: number; status: number; message: string }
  | { type: "resync"; id: number }
  | { type: typeof HEARTBEAT_TYPE; id?: undefined }

/** One canvas on the shared socket. A socket each would use up the browser's connections per host. */
interface Channel {
  canvasKey: string
  sinceRevision: number
  link: CanvasLink
}

// By the id that tags the frames of the channel
const channels = new Map<number, Channel>()
let nextChannelId = 0
let socket: WebSocket | null = null

function sendSubscribe(id: number, { canvasKey, sinceRevision }: Channel): void {
  socket?.send(JSON.stringify({ type: "subscribe", id, canvasKey, sinceRevision }))
}

function isSocketOpen(): boolean {
  return socket?.readyState === WebSocket.OPEN
}

function receive(frame: CanvasServerFrame): void {
  for (const { link } of channels.values()) link.heard(frame.type)
  if (frame.type === HEARTBEAT_TYPE) return
  const link = channels.get(frame.id)?.link
  if (!link) return
  switch (frame.type) {
    case "subscribed":
      return link.opened()
    case "batch":
      return link.deliver(frame.batch, frame.batch.revision)
    case "error":
      return link.dropped()
    case "resync":
      return link.resync()
  }
}

function openSocket(): WebSocket {
  const opened = openWebSocket(canvasSocketUrl(), (data) => receive(JSON.parse(String(data)) as CanvasServerFrame))
  opened.onopen = () => {
    for (const [id, channel] of channels) sendSubscribe(id, channel)
  }
  opened.onclose = breakSocket
  return opened
}

function closeSocket(): void {
  if (!socket) return
  socket.onopen = socket.onmessage = socket.onclose = null
  socket.close()
  socket = null
}

/** Drop every canvas with the socket: one that stayed on it would keep it in use for the others' reconnects. */
function breakSocket(): void {
  closeSocket()
  for (const { link } of [...channels.values()]) link.dropped()
}

function openChannel(canvasKey: string, sinceRevision: number, link: CanvasLink): StreamTransport {
  const id = nextChannelId++
  const channel = { canvasKey, sinceRevision, link }
  channels.set(id, channel)
  socket ??= openSocket()
  if (isSocketOpen()) sendSubscribe(id, channel)
  return {
    close() {
      channels.delete(id)
      if (channels.size === 0) closeSocket()
      else if (isSocketOpen()) socket?.send(JSON.stringify({ type: "unsubscribe", id }))
    },
    breakOff: breakSocket,
  }
}

function openGuestFeed(endpoint: CanvasEndpoint, revision: number, link: CanvasLink): StreamTransport {
  return openEventSource(canvasMutationStreamUrl(endpoint, revision), link, {
    batch(message) {
      const batch = JSON.parse((message as MessageEvent<string>).data) as CanvasAcceptedBatch
      link.deliver(batch, batch.revision)
    },
    resync: () => link.resync(),
  })
}

function openCanvasFeed(endpoint: CanvasEndpoint, revision: number, link: CanvasLink): StreamTransport {
  if (!endpoint.startsWith(OWNED_CANVAS_PREFIX)) return openGuestFeed(endpoint, revision, link)
  const canvasKey = endpoint.slice(OWNED_CANVAS_PREFIX.length).split("/").map(decodeURIComponent).join("/")
  return openChannel(canvasKey, revision, link)
}

/**
 * Receive every batch of a canvas after `sinceRevision` (the snapshot's revision) once and in order. Returns the unsubscribe.
 * `onResync` says that the server no longer holds those batches and that this subscription ended: load the snapshot again
 * and subscribe from its revision.
 */
export function subscribeToCanvasMutationBatches(
  endpoint: CanvasEndpoint,
  sinceRevision: number,
  onBatch: (batch: CanvasAcceptedBatch) => void,
  onConnectionState: (state: ConnectionState) => void,
  onResync: () => void,
): () => void {
  const stream = createReconnectingStream<CanvasAcceptedBatch, number>({
    connect(cursor, link) {
      // Batches the snapshot already holds are then dropped when the server replays them
      if (cursor === null) link.advance(sinceRevision)
      return openCanvasFeed(endpoint, cursor ?? sinceRevision, link)
    },
    isAfter: (revision, previous) => revision > previous,
    backoff: RECONNECT_BACKOFF,
  })
  const stopState = stream.subscribeState(onConnectionState)
  const unsubscribe = stream.subscribe({
    onFrame: onBatch,
    onResync() {
      close()
      onResync()
    },
  })
  function close(): void {
    unsubscribe()
    stopState()
  }
  return close
}
