// The canvas mutation feeds: accepted mutation batches of one canvas after a known revision.
// - An owner's canvases share the page's one WebSocket (`WS /api/canvases/ws`), so open canvases do not use up the
//   browser's connections per host. A share link's guest follows its canvas by SSE (`<canvas endpoint>/stream`)
// - Each subscription is a stream of the shared core (`connection.ts`): backoff, resume, connection state. On the shared
//   socket its connection is a channel: `subscribed` opens it, an `error` frame or a closed socket drops it
// - The server removes old revisions: asked to follow from one it no longer reaches, it answers `resync`. That ends the
//   subscription, and the subscriber loads the snapshot and subscribes again from its revision
// - The socket opens with the first channel and closes with the last
// - Every (re)connect resumes after the last delivered revision (`sinceRevision`), starting from the caller's snapshot
// - The core drops batches at or below the delivered revision, so a replay never reaches a subscriber twice
import type { CanvasAcceptedBatch } from "@/lib/domain/canvasDocument"
import type { CanvasEndpoint } from "../api/canvases"
import { canvasMutationStreamUrl, canvasSocketUrl } from "../urls"
import { createReconnectingStream, type ConnectionState, type StreamLink, type StreamTransport } from "./connection"

const RECONNECT_BACKOFF = { initialMs: 250, maxMs: 5_000 }
const OWNED_CANVAS_PREFIX = "/canvases/"

type CanvasLink = StreamLink<CanvasAcceptedBatch, number>

type CanvasServerFrame =
  | { type: "subscribed"; id: number }
  | { type: "batch"; id: number; batch: CanvasAcceptedBatch }
  | { type: "error"; id: number; status: number; message: string }
  | { type: "resync"; id: number }

interface Channel {
  canvasKey: string
  sinceRevision: number
  link: CanvasLink
}

// The channels on the socket by their id, which tags every frame of theirs.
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
  const opened = new WebSocket(canvasSocketUrl())
  opened.onopen = () => {
    for (const [id, channel] of channels) sendSubscribe(id, channel)
  }
  opened.onmessage = (message) => receive(JSON.parse(String(message.data)) as CanvasServerFrame)
  opened.onclose = () => {
    socket = null
    for (const { link } of [...channels.values()]) link.dropped()
  }
  return opened
}

function closeSocket(): void {
  if (!socket) return
  socket.onopen = socket.onmessage = socket.onclose = null
  socket.close()
  socket = null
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
  }
}

function openEventSource(endpoint: CanvasEndpoint, revision: number, link: CanvasLink): StreamTransport {
  const source = new EventSource(canvasMutationStreamUrl(endpoint, revision))
  source.onopen = () => link.opened()
  source.addEventListener("batch", (message) => {
    const batch = JSON.parse((message as MessageEvent<string>).data) as CanvasAcceptedBatch
    link.deliver(batch, batch.revision)
  })
  source.addEventListener("resync", () => link.resync())
  source.onerror = () => link.dropped()
  return { close: () => source.close() }
}

function openCanvasFeed(endpoint: CanvasEndpoint, revision: number, link: CanvasLink): StreamTransport {
  if (!endpoint.startsWith(OWNED_CANVAS_PREFIX)) return openEventSource(endpoint, revision, link)
  const canvasKey = endpoint.slice(OWNED_CANVAS_PREFIX.length).split("/").map(decodeURIComponent).join("/")
  return openChannel(canvasKey, revision, link)
}

/**
 * Subscribe to one canvas's gapless batch feed after `sinceRevision` (the snapshot's revision).
 * `onConnectionState` receives every change of this stream's connection state. Returns the unsubscribe.
 * `onResync` is called once, after this subscription ended: load the snapshot again and subscribe from its revision.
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
      // The first connection starts at the snapshot, so the core drops replayed batches it already holds.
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
