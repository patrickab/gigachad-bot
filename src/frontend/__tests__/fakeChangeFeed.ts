// A change feed whose events a test sends itself, in place of `@/lib/client/streams/changes`.
// Load it in `vi.hoisted`; it imports none of the modules it stands in for.
import type { ChangeEvent } from "@/lib/client"

const listeners = new Set<(event: ChangeEvent) => void>()

/** For `@/lib/client/streams/changes`. */
export const changeFeed = () => ({
  syncCursorReady: async () => {},
  subscribeToChanges: (listener: (event: ChangeEvent) => void) => {
    listeners.add(listener)
    return () => { listeners.delete(listener) }
  },
})

/** Announce that another device wrote the chat `historyFile`. */
export function announceChatWrite(historyFile: string): void {
  const event: ChangeEvent = { seq: 1, resource_kind: "document", resource_key: `chat/${historyFile}`, version: 1, operation: "write", device_id: "other-device" }
  listeners.forEach((listener) => listener(event))
}
