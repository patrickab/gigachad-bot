import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { ThreadStatus, ThreadSummary } from "@/lib/domain/threads"
import { startPiNotifications, type PiNotificationTabs } from "../notifications"

const store = vi.hoisted(() => ({
  listeners: new Set<(threads: ThreadSummary[]) => void>(),
  markThreadRead: vi.fn(),
}))

// The thread list as the notifications see it: each read of the user's threads
vi.mock("@/lib/client/state/sessionRows", () => ({
  markThreadRead: store.markThreadRead,
  observeSessionThreads(listener: (threads: ThreadSummary[]) => void) {
    store.listeners.add(listener)
    return () => store.listeners.delete(listener)
  },
}))

/** The Notification API as far as the notifications use it. */
class FakeNotification {
  static permission: NotificationPermission = "granted"
  static requestPermission = vi.fn(async () => FakeNotification.permission)
  static shown: FakeNotification[] = []
  onclick: (() => void) | null = null
  onclose: (() => void) | null = null
  closed = false

  constructor(readonly title: string, readonly options: NotificationOptions) {
    FakeNotification.shown.push(this)
  }

  close() {
    this.closed = true
    this.onclose?.()
  }
}

let visibility: DocumentVisibilityState = "visible"
let active: string | null = null
const tabs: PiNotificationTabs = {
  activeThread: () => active,
  titleOf: (threadId) => threadId === "t1" ? "Fix the parser" : null,
  open: vi.fn(),
}
let stop: () => void = () => {}

function thread(threadId: string, status: ThreadStatus): ThreadSummary {
  return {
    threadId, title: threadId, cwd: "/git/proj", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: "2026-01-01T00:00:00Z", updatedAt: "2026-01-01T00:00:00Z", status, archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null,
  }
}

/** Deliver a read of the thread list and let the permission check (a few promise hops) settle. */
async function deliver(threads: ThreadSummary[]) {
  for (const listener of store.listeners) listener(threads)
  for (let hop = 0; hop < 5; hop++) await Promise.resolve()
}

/** Deliver a read of the thread list with these statuses. */
async function read(statuses: Record<string, ThreadStatus>) {
  await deliver(Object.entries(statuses).map(([threadId, status]) => thread(threadId, status)))
}

/** A run of `threadId` seen starting, then ending in `status`. */
async function run(threadId: string, status: ThreadStatus = "idle") {
  await read({ [threadId]: "running" })
  await read({ [threadId]: status })
}

const shown = () => FakeNotification.shown.map(({ title, options, closed }) => ({ title, body: options.body, tag: options.tag, closed }))

beforeEach(() => {
  FakeNotification.permission = "granted"
  FakeNotification.shown = []
  FakeNotification.requestPermission.mockClear()
  store.markThreadRead.mockClear()
  vi.mocked(tabs.open).mockClear()
  visibility = "visible"
  active = null
  vi.stubGlobal("Notification", FakeNotification)
  vi.spyOn(document, "visibilityState", "get").mockImplementation(() => visibility)
  stop = startPiNotifications(tabs)
})

afterEach(() => {
  stop()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe("startPiNotifications", () => {
  it("notifies a finished run, a waiting dialog and a failed run, tagged by thread and type", async () => {
    await run("t1")
    await run("t1", "waiting")
    await run("t2", "failed")
    expect(shown()).toEqual([
      { title: "Fix the parser", body: "Finished", tag: "t1:settled", closed: false },
      { title: "Fix the parser", body: "Waiting for your answer", tag: "t1:waiting", closed: false },
      { title: "t2", body: "Run failed", tag: "t2:failed", closed: false },
    ])
  })

  it("stays silent for a thread first seen and for the settle of a failed run", async () => {
    await read({ t1: "idle", t2: "waiting" })
    expect(shown()).toEqual([])
    await run("t1", "failed")
    await read({ t1: "idle" })
    expect(shown().map(({ tag }) => tag)).toEqual(["t1:failed"])
    // The next run finishes normally
    await run("t1")
    expect(shown().map(({ tag }) => tag)).toEqual(["t1:failed", "t1:settled"])
  })

  it("replaces a repeat of the same thread and type", async () => {
    await run("t1")
    await run("t1")
    expect(shown().map(({ tag, closed }) => [tag, closed])).toEqual([["t1:settled", true], ["t1:settled", false]])
  })

  it("keeps notifying and stops cleanly where a notification cannot be closed", async () => {
    class UnclosableNotification extends FakeNotification {
      constructor(title: string, options: NotificationOptions) {
        super(title, options)
        Object.defineProperty(this, "close", { value: undefined })
      }
    }
    vi.stubGlobal("Notification", UnclosableNotification)
    await run("t1")
    await run("t1")
    expect(shown().map(({ tag }) => tag)).toEqual(["t1:settled", "t1:settled"])
    expect(stop).not.toThrow()
  })

  it("dismisses a thread's notifications once the thread is read", async () => {
    await run("t1", "waiting")
    await run("t2", "failed")
    active = "t1"
    document.dispatchEvent(new Event("visibilitychange"))
    expect(shown().map(({ tag, closed }) => [tag, closed])).toEqual([["t1:waiting", true], ["t2:failed", false]])
  })

  it("skips the thread in view and marks it read, but notifies once the page is hidden", async () => {
    active = "t1"
    await run("t1")
    await run("t1", "waiting")
    expect(shown()).toEqual([])
    expect(store.markThreadRead).toHaveBeenCalledWith("t1")
    await run("t2", "waiting")
    expect(shown().map(({ tag }) => tag)).toEqual(["t2:waiting"])
    visibility = "hidden"
    await run("t1")
    expect(shown().map(({ tag }) => tag)).toEqual(["t2:waiting", "t1:settled"])
  })

  it("marks the thread in view read when the page becomes visible", () => {
    active = "t1"
    document.dispatchEvent(new Event("visibilitychange"))
    expect(store.markThreadRead).toHaveBeenCalledWith("t1")
  })

  it("focuses the window and the thread's tab on click", async () => {
    const focus = vi.spyOn(window, "focus").mockImplementation(() => {})
    await run("t1")
    FakeNotification.shown[0].onclick?.()
    expect(focus).toHaveBeenCalled()
    expect(tabs.open).toHaveBeenCalledWith(thread("t1", "idle"))
    expect(FakeNotification.shown[0].closed).toBe(true)
  })

  it("names a thread without a tab by its title and asks to open it on click", async () => {
    vi.spyOn(window, "focus").mockImplementation(() => {})
    const untabbed = (status: ThreadStatus) => ({ ...thread("t2", status), title: "Tidy the docs" })
    await deliver([untabbed("running")])
    await deliver([untabbed("waiting")])
    expect(shown().map(({ title }) => title)).toEqual(["Tidy the docs"])
    FakeNotification.shown[0].onclick?.()
    expect(tabs.open).toHaveBeenCalledWith(untabbed("waiting"))
  })

  it("asks for permission on the first event and shows nothing when denied", async () => {
    FakeNotification.permission = "default"
    FakeNotification.requestPermission.mockImplementationOnce(async () => (FakeNotification.permission = "denied"))
    await run("t1")
    expect(FakeNotification.requestPermission).toHaveBeenCalledTimes(1)
    expect(shown()).toEqual([])
    await run("t1")
    expect(FakeNotification.requestPermission).toHaveBeenCalledTimes(1)
  })
})
