// Opens the WebSockets and EventSources of the stream clients and parses their JSON messages. The performance records see
// only messages of connections opened here.
import { currentConnectionPool, isCredentialedPool, leaveConnectionPool } from "../http/connectionPool"
import { reportStreamMessage } from "../setup"
import { HEARTBEAT_TYPE, type StreamLink, type StreamTransport } from "./connection"

/** A WebSocket whose messages go to `onMessage`; binary ones arrive as `ArrayBuffer`. */
export function openWebSocket(url: string, onMessage: (data: string | ArrayBuffer) => void): WebSocket {
  const socket = new WebSocket(url)
  socket.binaryType = "arraybuffer"
  socket.onmessage = ({ data }: MessageEvent<string | ArrayBuffer>) => {
    reportStreamMessage(data)
    onMessage(data)
  }
  return socket
}

/** The JSON of a backend message. One that is no JSON is reported on the console and answers null: the connection goes on. */
export function parseMessage<Message>(data: unknown): Message | null {
  try {
    return JSON.parse(String(data)) as Message
  } catch (error) {
    console.error("Ignored a message of the backend that is no JSON.", error)
    return null
  }
}

interface JsonSocketHooks {
  /** The socket takes messages. Runs before `link.opened()`, which it may call itself to act after it. */
  onOpen?(socket: WebSocket): void
  /** The open or opening socket is gone: it broke or the stream closed it. */
  onClosed?(): void
}

/** One connection of a stream over a WebSocket of JSON messages; `readFrame` answers null for a message to ignore. */
export function openJsonSocket<Frame, Message extends { type?: unknown }>(
  url: string,
  link: StreamLink<Frame, never>,
  readFrame: (message: Message) => Frame | null,
  { onOpen, onClosed }: JsonSocketHooks = {},
): StreamTransport {
  const socket = openWebSocket(url, (data) => {
    const message = parseMessage<Message>(data)
    link.heard(message?.type)
    if (message === null || message.type === HEARTBEAT_TYPE) return
    const frame = readFrame(message)
    if (frame !== null) link.deliver(frame)
  })
  socket.onopen = () => {
    onOpen?.(socket)
    link.opened()
  }
  // The link then closes this transport, which calls `onClosed`
  socket.onclose = () => link.dropped()
  return {
    close() {
      socket.onopen = socket.onmessage = socket.onclose = null
      onClosed?.()
      socket.close()
    },
  }
}

/**
 * One connection of a stream over server-sent events, which go to `listeners` by their name. It shares its connection with
 * requests: after a drop, which `onDropped` reports, the next one and later requests take a fresh one.
 */
export function openEventSource<Frame, Cursor>(
  url: string,
  link: StreamLink<Frame, Cursor>,
  listeners: Record<string, (event: Event) => void>,
  onDropped: () => void = link.dropped,
): Required<StreamTransport> {
  const pool = currentConnectionPool()
  const source = new EventSource(url, { withCredentials: isCredentialedPool(pool) })
  const hear = (event: Event) => {
    reportStreamMessage((event as MessageEvent<string>).data, event.type)
    link.heard(event.type)
  }
  source.addEventListener(HEARTBEAT_TYPE, hear)
  for (const [type, listener] of Object.entries(listeners)) {
    source.addEventListener(type, hear)
    source.addEventListener(type, listener)
  }
  const breakOff = () => {
    leaveConnectionPool(pool)
    onDropped()
  }
  source.onopen = () => link.opened()
  source.onerror = breakOff
  return { close: () => source.close(), breakOff }
}
