// The phone UI in the app notifies about the user's sessions, except the one its address shows.
import { act, render } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { threadSummary } from "@/__tests__/threadFixtures"
import { GATHER_MS } from "@/features/threads/notificationRules"
import type { ThreadStatus, ThreadSummary } from "@/lib/domain/threads"
import { MobileClient } from "../MobileClient"

const app = vi.hoisted(() => ({ notify: vi.fn(async () => {}), listeners: new Set<(threads: ThreadSummary[]) => void>() }))

vi.mock("@/lib/platform", () => ({
  platform: { kind: "desktop", serverOrigin: () => "https://host.example", notify: app.notify, closeNotification: () => {} },
}))
vi.mock("@/lib/client/state/sessionRows", async (importOriginal) => ({
  ...await importOriginal<object>(),
  markThreadRead: vi.fn(),
  observeSessionThreads(listener: (threads: ThreadSummary[]) => void) {
    app.listeners.add(listener)
    return () => app.listeners.delete(listener)
  },
}))

const read = (status: ThreadStatus) => act(async () => {
  for (const listener of app.listeners) listener(["shown", "other"].map((id) => threadSummary(id, { title: id, status })))
})

it("notifies about a session other than the one on screen", async () => {
  vi.useFakeTimers()
  vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible")
  window.history.replaceState(null, "", "/m/thread?id=shown")
  const { unmount } = render(<MobileClient>{null}</MobileClient>)
  await act(() => vi.dynamicImportSettled())

  await read("running")
  await read("waiting")
  await act(() => vi.advanceTimersByTimeAsync(GATHER_MS))

  expect(app.notify.mock.calls).toEqual([["other", expect.objectContaining({ body: "Waiting for your answer" })]])
  unmount()
  window.history.replaceState(null, "", "/")
  vi.useRealTimers()
})
