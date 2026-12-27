// The backend's factory change notices for tests: a fake of the page's one notice socket, below the real stream code.
import { vi } from "vitest"
import type { FactoryTopic } from "@/lib/client"

let latestSocket: FakeSocket | null = null

class FakeSocket {
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onclose: (() => void) | null = null

  constructor() {
    // eslint-disable-next-line @typescript-eslint/no-this-alias -- the stream code keeps its socket to itself
    latestSocket = this
  }

  close() {}
}

/** Give the page the fake socket; the stream may keep it for later tests of the file. */
export function stubNoticeSocket(): void {
  vi.stubGlobal("WebSocket", FakeSocket)
}

/** Tell every open view that `topics` changed. */
export function sendNotice(topics: readonly FactoryTopic[]): void {
  latestSocket?.onmessage?.({ data: JSON.stringify({ type: "factory_changed", topics }) })
}
