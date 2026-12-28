// The backend's end of the factory notice socket, for tests that keep the real notice stream.
// Call `stubNoticeSocket` once per test file: the page's stream holds its socket across the file's tests.
import { vi } from "vitest"

class FakeNoticeSocket {
  static latest: FakeNoticeSocket | null = null
  onopen: (() => void) | null = null
  onmessage: ((event: { data: string }) => void) | null = null
  onclose: (() => void) | null = null

  constructor() {
    FakeNoticeSocket.latest = this
  }

  close() {}
}

export function stubNoticeSocket() {
  vi.stubGlobal("WebSocket", FakeNoticeSocket)
}

/** A change notice; without `topics` it says that everything may have changed. */
export function sendNotice(topics?: readonly string[]) {
  FakeNoticeSocket.latest?.onmessage?.({ data: JSON.stringify({ type: "factory_changed", topics }) })
}

/** Needs fake timers. */
export async function reopenNoticeSocket() {
  const dropped = FakeNoticeSocket.latest
  dropped?.onopen?.()
  dropped?.onclose?.()
  await vi.waitUntil(() => FakeNoticeSocket.latest !== dropped)
  FakeNoticeSocket.latest?.onopen?.()
}
