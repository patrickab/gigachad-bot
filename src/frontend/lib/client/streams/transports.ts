// The only place a stream client opens a WebSocket or an EventSource: every message is reported to the platform
// (`onStreamMessage`, for the performance records) before the client gets it.
// - A client opening its own `WebSocket` or `EventSource` would be missing from those records
// - An EventSource reports only the events listed here, so a client passes its listeners in instead of adding them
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

/** An EventSource whose named events go to `listeners`, keyed by event name. */
export function openEventSource(url: string, listeners: Record<string, (event: Event) => void>): EventSource {
  const source = new EventSource(url)
  for (const [type, listener] of Object.entries(listeners)) {
    source.addEventListener(type, reportEvent)
    source.addEventListener(type, listener)
  }
  return source
}
