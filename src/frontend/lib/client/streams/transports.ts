// Opens the WebSockets and EventSources of the stream clients. The performance records see only messages of connections
// opened here.
import { reportStreamMessage } from "../setup"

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
