// The live connection of an open plugin page: it keeps the plugin's server running and tells when to read again.
import { apiWsUrl } from "../urls"
import { createReconnectingStream } from "./connection"
import { openJsonSocket } from "./transports"

/** `changed`: the plugin's data changed. `reload`: its files did, so its page has to load again. */
export type PluginEvent = "changed" | "reload"

function readEvent({ type }: { type?: unknown }): PluginEvent | null {
  return type === "changed" || type === "reload" ? type : null
}

/** Report the plugin's events to `onEvent` until the returned function is called, after a reconnect a `changed`. */
export function watchPlugin(slug: string, name: string, onEvent: (event: PluginEvent) => void): () => void {
  const path = `/plugins/${encodeURIComponent(slug)}/${encodeURIComponent(name)}/live`
  const stream = createReconnectingStream<PluginEvent>({
    connect: (_cursor, link) => openJsonSocket(apiWsUrl(path), link, readEvent),
  })
  return stream.subscribe({ onFrame: onEvent, onResync: () => onEvent("changed") })
}
