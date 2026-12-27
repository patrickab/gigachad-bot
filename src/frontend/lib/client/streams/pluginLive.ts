// The live socket of one open plugin page (`WS /api/plugins/{slug}/{name}/live`): it keeps the plugin's server running and tells when to read again.
// - `changed`: the plugin's data changed. `reload`: its files did, so its page is loaded again
// - Cursorless: a reopen after a drop reports `changed`, since a change during the outage was missed
import { apiWsUrl } from "../urls"
import { createReconnectingStream } from "./connection"
import { openWebSocket } from "./transports"

export type PluginEvent = "changed" | "reload"

function eventOf(data: unknown): PluginEvent | null {
  try {
    const { type } = JSON.parse(String(data)) as { type?: unknown }
    return type === "changed" || type === "reload" ? type : null
  } catch {
    return null
  }
}

/** Report the plugin's events to `onEvent` until the returned function is called. */
export function watchPlugin(slug: string, name: string, onEvent: (event: PluginEvent) => void): () => void {
  const path = `/plugins/${encodeURIComponent(slug)}/${encodeURIComponent(name)}/live`
  const stream = createReconnectingStream<PluginEvent>({
    connect: (_cursor, link) => {
      const socket = openWebSocket(apiWsUrl(path), (data) => {
        const event = eventOf(data)
        if (event) link.deliver(event)
      })
      socket.onopen = () => link.opened()
      socket.onclose = () => link.dropped()
      return {
        close() {
          socket.onclose = null
          socket.close()
        },
      }
    },
  })
  return stream.subscribe({ onFrame: onEvent, onResync: () => onEvent("changed") })
}
