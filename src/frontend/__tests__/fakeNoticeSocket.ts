// The backend's end of the factory notice socket, for tests that keep the real notice stream.
// Call `stubNoticeSocket` once per test file: the page's stream holds its socket across the file's tests.
import { vi } from "vitest"
import { FakeSocket } from "./fakeSocket"

const noticeSocket = () => FakeSocket.instances.at(-1)

export function stubNoticeSocket() {
  vi.stubGlobal("WebSocket", FakeSocket)
}

/** A change notice; without `topics` it says that everything may have changed. */
export function sendNotice(topics?: readonly string[]) {
  noticeSocket()?.receive({ type: "factory_changed", topics })
}

/** Needs fake timers. */
export async function reopenNoticeSocket() {
  const dropped = noticeSocket()
  dropped?.open()
  dropped?.drop()
  await vi.waitUntil(() => noticeSocket() !== dropped)
  noticeSocket()?.open()
}
