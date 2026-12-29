// Opens the WebSockets and EventSources of the stream clients and parses their JSON messages. The performance records see
// only messages of connections opened here.
import { reportStreamMessage } from "../setup"
import type { StreamLink, StreamTransport } from "./connection"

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
export function openJsonSocket<Frame, Message>(
  url: string,
  link: StreamLink<Frame, never>,
  readFrame: (message: Message) => Frame | null,
  { onOpen, onClosed }: JsonSocketHooks = {},
): StreamTransport {
  const socket = openWebSocket(url, (data) => {
    const message = parseMessage<Message>(data)
    const frame = message === null ? null : readFrame(message)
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

function reportEvent(event: Event): void {
  reportStreamMessage((event as MessageEvent<string>).data, event.type)
}

/** An EventSource whose events go to `listeners` by their name. One added to it later is missing from the performance records. */
export function openEventSource(url: string, listeners: Record<string, (event: Event) => void>): EventSource {
  const source = new EventSource(url)
  for (const [type, listener] of Object.entries(listeners)) {
    source.addEventListener(type, reportEvent)
    source.addEventListener(type, listener)
  }
  return source
}
