// Tests which desktop notifications agent threads raise, when they close and what a click on one does.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { openWorkspace, sharedWorkspaceRead, threadSummary } from "@/__tests__/threadFixtures"
import { noteOwnInterrupt } from "@/features/threads/ownInterrupts"
import { resetResources, threadWorkspaceResource } from "@/lib/client"
import type { ThreadStatus, ThreadSummary, ThreadWorkspace } from "@/lib/domain/threads"
import { GATHER_MS } from "../notificationRules"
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

/** What the backend tells of the sessions' work. */
const work = vi.hoisted(() => ({ subagentThreads: [] as string[], workspaces: {} as Record<string, unknown> }))

vi.mock("@/lib/client/api", async (importOriginal) => {
  const readThreadWorkspace = async (threadId: string) => ({ workspace: (work.workspaces[threadId] ?? null) as ThreadWorkspace | null, preview: null })
  return {
    ...(await importOriginal<object>()),
    readSubagentThreads: async () => work.subagentThreads,
    readThreadWorkspace,
    readThreadWorkspaceChanges: (versions: Record<string, string | null>) => sharedWorkspaceRead(readThreadWorkspace)(versions),
  }
})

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

const thread = (threadId: string, status: ThreadStatus) => threadSummary(threadId, { title: threadId, status })

/** Deliver a read of the thread list; its news are still gathered. */
async function deliver(threads: ThreadSummary[]) {
  for (const listener of store.listeners) listener(threads)
  await vi.advanceTimersByTimeAsync(0)
}

/** Let the news of the last reads go out. */
const gather = () => vi.advanceTimersByTimeAsync(GATHER_MS)

/** Deliver a read of the thread list with these statuses. */
async function read(statuses: Record<string, ThreadStatus>) {
  await deliver(Object.entries(statuses).map(([threadId, status]) => thread(threadId, status)))
}

/** A run of `threadId` seen starting, then ending in `status`, and its notification. */
async function run(threadId: string, status: ThreadStatus = "idle") {
  await read({ [threadId]: "running" })
  await read({ [threadId]: status })
  await gather()
}

const shown = () => FakeNotification.shown.map(({ title, options, closed }) => ({ title, body: options.body, tag: options.tag, closed }))

beforeEach(() => {
  vi.useFakeTimers()
  resetResources()
  work.subagentThreads = []
  work.workspaces = {}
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
  vi.useRealTimers()
})

describe("startPiNotifications", () => {
  it("notifies a finished run, a waiting dialog and a failed run, tagged by thread and type", async () => {
    await run("t1")
    await run("t1", "waiting")
    await run("t2", "failed")
    expect(shown()).toEqual([
      { title: "Fix the parser", body: "Finished", tag: "t1:finished", closed: false },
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
    expect(shown().map(({ tag }) => tag)).toEqual(["t1:failed", "t1:finished"])
  })

  it("replaces a repeat of the same thread and type", async () => {
    await run("t1")
    await run("t1")
    expect(shown().map(({ tag, closed }) => [tag, closed])).toEqual([["t1:finished", true], ["t1:finished", false]])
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
    expect(shown().map(({ tag }) => tag)).toEqual(["t1:finished", "t1:finished"])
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
    expect(shown().map(({ tag }) => tag)).toEqual(["t2:waiting", "t1:finished"])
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
    await gather()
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

  it("names sessions that end together in one notification, which closes once all were seen", async () => {
    await read({ t1: "running", t2: "running" })
    await read({ t1: "idle", t2: "waiting" })
    await gather()
    expect(shown()).toEqual([{
      title: "1 of 2 sessions needs you", body: "t2: Waiting for your answer\nFix the parser: Finished", tag: "t2:waiting t1:finished", closed: false,
    }])
    for (const [seen, isClosed] of [["t2", false], ["t1", true]] as const) {
      active = seen
      document.dispatchEvent(new Event("visibilitychange"))
      expect(shown()[0].closed).toBe(isClosed)
    }
  })

  it("stays silent when the user stopped the run himself, but not about the next one", async () => {
    await read({ stopped: "running" })
    noteOwnInterrupt("stopped")
    await read({ stopped: "idle" })
    await gather()
    expect(shown()).toEqual([])
    await vi.advanceTimersByTimeAsync(60_000)
    await run("stopped")
    expect(shown().map(({ tag }) => tag)).toEqual(["stopped:finished"])
  })

  it("stays silent while subagents go on working for the session", async () => {
    work.subagentThreads = ["t1"]
    await run("t1")
    expect(shown()).toEqual([])
    work.subagentThreads = []
    await run("t1")
    expect(shown().map(({ tag }) => tag)).toEqual(["t1:finished"])
  })

  it.each<[string, Partial<ThreadWorkspace>, string[]]>([
    ["landed", { state: "landed" }, ["t1:merged"]],
    ["failed", { last_land: { ok: false, reason: "gates" } as ThreadWorkspace["last_land"] }, ["t1:mergeFailed"]],
    ["went back to the agent", { follow_up: { kind: "fix" } as unknown as ThreadWorkspace["follow_up"] }, []],
  ])("tells of a merge after the run only how it ended: %s", async (_, end, tags) => {
    work.workspaces.t1 = openWorkspace({ state: "landing" })
    await run("t1")
    expect(shown()).toEqual([])
    work.workspaces.t1 = openWorkspace(end)
    await vi.advanceTimersByTimeAsync(20_000)
    expect(shown().map(({ tag }) => tag)).toEqual(tags)
  })

  it("stays silent while the agent's fix of a failed merge is followed by the next try, then tells how that ended", async () => {
    work.workspaces.t1 = openWorkspace({ follow_up: { kind: "fix" } as unknown as ThreadWorkspace["follow_up"] })
    await run("t1")
    await vi.advanceTimersByTimeAsync(20_000)
    expect(shown()).toEqual([])
    work.workspaces.t1 = openWorkspace({ state: "landed" })
    await vi.advanceTimersByTimeAsync(20_000)
    expect(shown().map(({ tag }) => tag)).toEqual(["t1:merged"])
  })

  it("follows a merge the user started in the session's tab", async () => {
    await read({ t1: "idle" })
    threadWorkspaceResource("t1").set({ workspace: openWorkspace({ state: "landing" }), preview: null })
    work.workspaces.t1 = openWorkspace({ state: "landed" })
    await vi.advanceTimersByTimeAsync(20_000)
    expect(shown().map(({ tag }) => tag)).toEqual(["t1:merged"])
  })

  it("holds a finished run while the user writes, until the message is sent", async () => {
    document.body.innerHTML = '<div data-composer><div contenteditable>Please also</div></div>'
    const editor = document.querySelector<HTMLElement>("[contenteditable]")!
    editor.dispatchEvent(new Event("input", { bubbles: true }))
    await read({ t1: "running", t2: "running" })
    await read({ t1: "idle", t2: "waiting" })
    await gather()
    expect(shown().map(({ tag }) => tag)).toEqual(["t2:waiting"])
    editor.textContent = ""
    await vi.advanceTimersByTimeAsync(1_000)
    expect(shown().map(({ tag }) => tag)).toEqual(["t2:waiting", "t1:finished"])
    document.body.innerHTML = ""
  })
})
