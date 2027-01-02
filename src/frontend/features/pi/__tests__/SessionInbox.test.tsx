// Tests the sidebar's inbox of agent sessions.
import { afterEach, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { stubFakeSocket } from "@/__tests__/fakeSocket"
import { openViews, SIDEBAR_DOCK } from "@/components/ui/snap-view/openViews"
import { fakeTabContext } from "@/__tests__/tabFixtures"
import { openWorkspace, threadSummary } from "@/__tests__/threadFixtures"
import { TabContext, type Tab } from "@/contexts/TabContext"
import { markThreadRead, sessionRowsResource, threadWorkspaceResource } from "@/lib/client"
import type { ThreadSummary, ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"
import { EnclosingDocument, useSavesOnMove } from "@/features/editor/openDocuments"
import { frontThread } from "../frontThread"
import { inboxOrder, SessionInbox } from "../SessionInbox"

const MINUTE = 60_000
const api = vi.hoisted(() => ({ threads: [] as ThreadSummary[], workspaces: {} as Record<string, ThreadWorkspace>, waves: [] as object[], unmerged: [] as string[], subagents: [] as string[], unmergedFailure: null as Error | null, unmergedHangs: false, workspaceFailure: null as Error | null, factory: vi.fn<(action: string, params: object) => void>(), archive: vi.fn<(threadId: string, archived: boolean) => Promise<void>>(), read: vi.fn<(threadId: string) => Promise<void>>(async () => {}), rename: vi.fn<(threadId: string, title: string) => Promise<void>>() }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchThreads: async () => api.threads,
  callFactory: async (action: string, params: object) => {
    api.factory(action, params)
    return { version: 1, waveRows: api.waves }
  },
  fetchPiRepositories: async () => [],
  readThreadWorkspace: async (threadId: string): Promise<ThreadWorkspaceState> => {
    if (api.workspaceFailure) throw api.workspaceFailure
    return { workspace: api.workspaces[threadId] ?? null, preview: null }
  },
  readUnmergedThreads: async (signal?: AbortSignal) => {
    if (api.unmergedHangs) return new Promise<string[]>((_, reject) => { signal?.addEventListener("abort", () => reject(signal.reason)) })
    if (api.unmergedFailure) throw api.unmergedFailure
    return api.unmerged
  },
  readSubagentThreads: async () => api.subagents,
  renameThread: (threadId: string, title: string) => api.rename(threadId, title),
  archiveThread: (threadId: string, archived: boolean) => api.archive(threadId, archived),
  markThreadReadNow: (threadId: string) => api.read(threadId),
}))
stubFakeSocket()

const FILE_START_MS = Date.now()

function thread(threadId: string, ageMs: number, archived = false): ThreadSummary {
  const at = new Date(FILE_START_MS - ageMs).toISOString()
  return threadSummary(threadId, { title: threadId, cwd: "/git/proj", createdAt: at, updatedAt: at, archived })
}

const FRONT_ITEM: Tab["workspaceItem"] = { kind: "pi", path: "proj", projectSlug: null, pi: { threadId: "front", repo: "/git/proj" } }
const cards = () => screen.queryAllByRole("button", { name: /^Archive / }).map((button) => button.getAttribute("aria-label")?.replace("Archive ", ""))

async function renderInbox(shown: string[]) {
  const onOpenItem = vi.fn()
  const dropItem = vi.fn()
  render(<TabContext.Provider value={fakeTabContext({ workspaceItem: FRONT_ITEM }, { dropItem })}>
    <SessionInbox onOpenItem={onOpenItem} />
  </TabContext.Provider>)
  await waitFor(() => expect(cards()).toEqual(shown))
  return { onOpenItem, dropItem }
}

const archiveCard = (title: string) => act(async () => { fireEvent.click(screen.getByRole("button", { name: `Archive ${title}` })) })

afterEach(() => {
  api.threads = []
  api.workspaces = {}
  api.waves = []
  api.unmerged = []
  api.subagents = []
  api.unmergedFailure = null
  api.workspaceFailure = null
  api.unmergedHangs = false
  api.factory.mockReset()
  api.archive.mockReset()
  api.read.mockClear()
  api.rename.mockReset()
})

it("lists the sessions of the last 8 hours and older ones waiting for the user, none archived, by what they need, and opens a picked one", async () => {
  api.threads = [thread("older", 479 * MINUTE), thread("past", 481 * MINUTE), thread("shelved", MINUTE, true), thread("newer", 5 * MINUTE),
    { ...thread("asking", 600 * MINUTE), status: "waiting" }, { ...thread("shelved question", 600 * MINUTE, true), status: "waiting" }]
  const { onOpenItem } = await renderInbox(["asking", "newer", "older"])
  fireEvent.click(screen.getByRole("button", { name: /older.*7h/ }))
  expect(onOpenItem).toHaveBeenCalledWith({ kind: "pi", path: "proj", projectSlug: null, pi: { threadId: "older", repo: "/git/proj" } }, false)
})

it("opens the factory instead for the session already in front, and leaves it with the next press", async () => {
  api.threads = [thread("front", MINUTE)]
  const { onOpenItem } = await renderInbox(["front"])
  frontThread.set({ threadId: "front", repo: "/git/proj", isFactorySession: true } as NonNullable<ReturnType<typeof frontThread.get>>)
  fireEvent.click(screen.getByText("front"))
  expect(onOpenItem).not.toHaveBeenCalled()
  expect(openViews.get().filter(({ dockedIn }) => dockedIn === SIDEBAR_DOCK).map(({ kind }) => kind)).toEqual(["factory"])
  fireEvent.click(screen.getByText("front"))
  expect(openViews.get()).toEqual([])
  frontThread.set(null)
})

it("keeps a pinned session past 8 hours, grouped as pinned, until it needs the user", async () => {
  api.threads = [{ ...thread("kept", 3000 * MINUTE), pinned: true }, thread("recent", MINUTE),
    { ...thread("kept question", 3000 * MINUTE), pinned: true, status: "waiting" }]
  await renderInbox(["kept question", "kept", "recent"])
  expect(within(screen.getByRole("region", { name: "Pinned" })).getByRole("button", { name: /^Archive / })).toHaveAccessibleName("Archive kept")
})

it("keeps a session with unmerged work past 8 hours as recent, marked, unless it is archived", async () => {
  api.threads = [thread("parked", 3000 * MINUTE), thread("merged", 3000 * MINUTE), thread("shelved", 3000 * MINUTE, true)]
  api.unmerged = ["parked", "shelved"]
  await renderInbox(["parked"])
  expect(within(screen.getByRole("region", { name: "Recent" })).getByRole("img", { name: "Unmerged changes" })).toBeTruthy()
})

const minutesAgo = (minutes: number) => new Date(FILE_START_MS - minutes * MINUTE).toISOString()
const readThread = (threadId: string, ageMinutes: number, readMinutesAgo: number, archived = false) => (
  { ...thread(threadId, ageMinutes * MINUTE, archived), readAt: minutesAgo(readMinutesAgo) }
)

it("keeps finished work as done until it is read, however old, then as recent for 8 hours from reading it", async () => {
  api.threads = [readThread("fresh", 400, 700), readThread("old", 600, 700), readThread("seen", 700, 690)]
  await renderInbox(["fresh", "old"])
  expect(within(screen.getByRole("region", { name: "Done" })).getAllByRole("button", { name: /^Archive / })).toHaveLength(2)

  act(() => { markThreadRead("fresh"); markThreadRead("old") })
  expect(cards()).toEqual(["fresh", "old"])
  expect(within(screen.getByRole("region", { name: "Recent" })).getAllByRole("button", { name: /^Archive / })).toHaveLength(2)
  expect(api.read.mock.calls).toEqual([["fresh"], ["old"]])
})

it("keeps a read session for 8 hours from its last activity or reading, whichever is later, and not once archived", async () => {
  api.threads = [readThread("active since", 60, 59), readThread("read now", 540, 1), readThread("read long ago", 540, 481),
    readThread("read and archived", 540, 1, true), thread("never timed", 540 * MINUTE)]
  await renderInbox(["active since", "read now"])
})

it("tells the backend again when a session already read is read once more, but not at every look", async () => {
  api.threads = [readThread("reopened", 540, 500)]
  await renderInbox([])
  act(() => { markThreadRead("reopened"); markThreadRead("reopened") })
  expect(cards()).toEqual(["reopened"])
  expect(api.read).toHaveBeenCalledTimes(1)
})

it("archives a card, closes the front tab's session, and shows the card again once restored", async () => {
  api.threads = [thread("front", MINUTE), thread("other", 2 * MINUTE)]
  api.archive.mockImplementation(async (threadId, archived) => { api.threads = api.threads.map((listed) => listed.threadId === threadId ? { ...listed, archived } : listed) })
  const { dropItem } = await renderInbox(["front", "other"])
  await archiveCard("front")
  expect(api.archive).toHaveBeenCalledWith("front", true)
  await waitFor(() => expect(cards()).toEqual(["other"]))
  expect(dropItem).toHaveBeenCalled()

  api.threads = api.threads.map((listed) => ({ ...listed, archived: false }))
  await act(async () => { sessionRowsResource.invalidate() })
  await waitFor(() => expect(cards()).toEqual(["front", "other"]))
})

it("shows the card again and says so when archiving fails", async () => {
  api.threads = [thread("other", MINUTE)]
  api.archive.mockRejectedValue(new Error("no backend"))
  await renderInbox(["other"])
  await archiveCard("other")
  await waitFor(() => expect(cards()).toEqual(["other"]))
  expect(screen.getByText(/no backend/)).toBeInTheDocument()
})

it("keeps a session and its tab when a file edited in it cannot be stored, and says so", async () => {
  function DiffEditor() {
    useSavesOnMove("checkout-diff:front", async () => false)
    return null
  }
  render(<EnclosingDocument path="front"><DiffEditor /></EnclosingDocument>)
  api.threads = [thread("front", MINUTE)]
  const { dropItem } = await renderInbox(["front"])
  await archiveCard("front")
  expect(screen.getByText(/could not be saved/)).toBeInTheDocument()
  expect(cards()).toEqual(["front"])
  expect(api.archive).not.toHaveBeenCalled()
  expect(dropItem).not.toHaveBeenCalled()
})

it("renames a session in place, and keeps the typed name when that fails", async () => {
  api.threads = [thread("other", MINUTE)]
  api.rename.mockRejectedValueOnce(new Error("no backend"))
  await renderInbox(["other"])
  fireEvent.click(screen.getByRole("button", { name: "Rename other" }))
  const field = screen.getByRole("textbox", { name: "Name of other" })
  fireEvent.change(field, { target: { value: "Roadmap" } })
  await act(async () => { fireEvent.keyDown(field, { key: "Enter" }) })
  expect(screen.getByText(/no backend/)).toBeInTheDocument()
  expect(field).toHaveValue("Roadmap")

  api.rename.mockImplementation(async (threadId, title) => { api.threads = api.threads.map((listed) => listed.threadId === threadId ? { ...listed, title } : listed) })
  await act(async () => { fireEvent.keyDown(field, { key: "Enter" }) })
  await waitFor(() => expect(cards()).toEqual(["Roadmap"]))
  expect(api.rename).toHaveBeenLastCalledWith("other", "Roadmap")
})

it("keeps the typed name while the session changes its group or grows too old", async () => {
  api.threads = [{ ...thread("other", 600 * MINUTE), status: "running" }, thread("still", MINUTE)]
  await renderInbox(["other", "still"])
  fireEvent.click(screen.getByRole("button", { name: "Rename other" }))
  const field = screen.getByRole("textbox", { name: "Name of other" })
  fireEvent.change(field, { target: { value: "Roadmap" } })

  api.threads = [thread("other", 600 * MINUTE), { ...thread("still", MINUTE), status: "waiting" }]
  await act(async () => { sessionRowsResource.invalidate() })
  await waitFor(() => expect(screen.getByRole("img", { name: "Waits for your answer" })).toBeInTheDocument())
  expect(screen.getByRole("textbox", { name: "Name of other" })).toBe(field)
  expect(field).toHaveValue("Roadmap")

  fireEvent.keyDown(field, { key: "Escape" })
  expect(cards()).toEqual(["still"])
  expect(screen.getByRole("region", { name: "Needs you" })).toBeInTheDocument()
})

it("marks the dot of a session that started a wave", async () => {
  api.threads = [{ ...thread("lead", MINUTE), status: "running", isSupervisor: true }, { ...thread("worker", 2 * MINUTE), status: "running" }]
  await renderInbox(["lead", "worker"])
  expect(screen.getAllByRole("img").map((dot) => dot.getAttribute("aria-label"))).toEqual(["Supervisor, Running", "Running"])
})

const workspace = (state: ThreadWorkspace["state"], followUp: ThreadWorkspace["follow_up"] = null) => openWorkspace({ state, follow_up: followUp })

it("keeps a running session past 8 hours, and lists an older one whose merge began in its tab", async () => {
  api.threads = [{ ...thread("long call", 90 * MINUTE), status: "running" }, thread("old", 600 * MINUTE)]
  await renderInbox(["long call"])
  api.workspaces = { old: workspace("landing") }
  act(() => threadWorkspaceResource("old").set({ workspace: workspace("landing"), preview: null }))
  await waitFor(() => expect(cards()).toEqual(["long call", "old"]))
  expect(within(screen.getByRole("region", { name: "Running" })).getByRole("img", { name: "Merging" })).toBeInTheDocument()
})

it("groups sessions by what they need, a review or merge of their work with the running ones", async () => {
  api.threads = [thread("done", MINUTE), { ...thread("working", 2 * MINUTE), status: "running" }, thread("reviewed", 3 * MINUTE), thread("merged", 4 * MINUTE),
    thread("scheduled", 5 * MINUTE), { ...thread("broken", 6 * MINUTE), status: "failed" }, { ...thread("asking", 7 * MINUTE), status: "waiting" }]
  api.workspaces = {
    done: workspace("open"), reviewed: workspace("reviewing"), merged: workspace("landing"),
    scheduled: workspace("open", { kind: "merge", attempt: null, max_attempts: 2, waits_for: [] }),
  }
  await renderInbox(["broken", "asking", "working", "reviewed", "merged", "scheduled", "done"])
  const group = (name: string) => within(screen.getByRole("region", { name }))
  expect(group("Needs you").getAllByRole("img").map((dot) => dot.getAttribute("aria-label"))).toEqual(["Failed", "Waits for your answer"])
  expect(group("Running").getAllByRole("img").map((dot) => dot.getAttribute("aria-label"))).toEqual(["Running", "Reviewing", "Merging", "Merge scheduled"])
  expect(group("Recent").getAllByRole("button", { name: /^Archive / })).toHaveLength(1)
})

it("counts an idle session whose subagents still work as running, one that waits or failed as needing the user", async () => {
  api.threads = [thread("scouting", 600 * MINUTE), { ...thread("asking", 600 * MINUTE), status: "waiting" }, { ...thread("broken", 600 * MINUTE), status: "failed" }, thread("older", 600 * MINUTE)]
  api.subagents = ["scouting", "asking", "broken"]
  await renderInbox(["asking", "broken", "scouting"])
  expect(within(screen.getByRole("region", { name: "Running" })).getByRole("img", { name: "Running subagents" })).toBeInTheDocument()
  expect((await inboxOrder()).map((row) => row.key)).toEqual(cards())
})

it("lists a failed merge nobody works on among those that need the user", async () => {
  const failed = (followUp: ThreadWorkspace["follow_up"] = null) => ({ ...workspace("open", followUp), last_land: { ok: false, commit: null, reason: "gates", detail: null } })
  api.threads = [thread("stuck", MINUTE), thread("stuck long", 600 * MINUTE), { ...thread("asking", 2 * MINUTE), status: "waiting" }, thread("repairing", 3 * MINUTE)]
  api.workspaces = { stuck: failed(), repairing: failed({ kind: "fix", attempt: 1, max_attempts: 2, waits_for: [] }) }
  await renderInbox(["stuck", "asking", "repairing"])
  api.workspaces["stuck long"] = failed()
  act(() => threadWorkspaceResource("stuck long").set({ workspace: failed(), preview: null }))
  await waitFor(() => expect(cards()).toEqual(["stuck", "asking", "stuck long", "repairing"]))
  const needs = within(screen.getByRole("region", { name: "Needs you" }))
  expect(needs.getAllByRole("img").map((dot) => dot.getAttribute("aria-label"))).toEqual(["Merge failed", "Waits for your answer", "Merge failed"])
})

it("moves sessions out of a folded group once their unmerged work tells of a failed or running merge, and reads no others", async () => {
  api.threads = [thread("quiet", MINUTE), thread("stuck", 2 * MINUTE), thread("landing", 3 * MINUTE)]
  api.unmerged = ["stuck", "landing"]
  api.workspaces = { stuck: { ...workspace("open"), last_land: { ok: false, commit: null, reason: "gates", detail: null } }, landing: workspace("landing") }
  localStorage.setItem(DEVICE_SETTINGS.inboxGroups.key, JSON.stringify(["Recent"]))
  try {
    await renderInbox(["stuck", "landing"])
    expect(within(screen.getByRole("region", { name: "Needs you" })).getByRole("img", { name: "Merge failed" })).toBeInTheDocument()
    expect(within(screen.getByRole("region", { name: "Running" })).getByRole("img", { name: "Merging" })).toBeInTheDocument()
    expect(threadWorkspaceResource("quiet").get()).toBeUndefined()
  } finally {
    localStorage.removeItem(DEVICE_SETTINGS.inboxGroups.key)
  }
})

it("does not ask for the user when there was nothing to merge", async () => {
  api.threads = [thread("empty", MINUTE)]
  api.workspaces = { empty: { ...workspace("open"), last_land: { ok: false, commit: null, reason: "empty", detail: null } } }
  await renderInbox(["empty"])
  expect(screen.queryByRole("region", { name: "Needs you" })).toBeNull()
})

it("shows a merge's share around its dot and its time left in place of the project", async () => {
  api.threads = [thread("merging", MINUTE)]
  const gate_progress = { gates: ["npm test"], finished: 0, started_at: "2026-01-01T00:00:00Z", usual_ms: [360_000], took_ms: [null], tests: { done: 30, total: 60, unit: "tests" }, status: null }
  api.workspaces = { merging: { ...workspace("landing"), gate_progress } }
  await renderInbox(["merging"])
  expect(screen.getByRole("img", { name: "Merging" }).querySelector("[data-share]")).toHaveAttribute("data-share", "50")
  expect(await screen.findByText("~3 min")).toBeInTheDocument()
  expect(screen.queryByText("proj")).toBeNull()
})

const wave = (origin: string | null, stage: string, running = true) => ({
  id: `${origin}-${stage}`, tag: "plan/wave", repo: "/git/proj", title: "wave", stage, reason: null, running, interrupted: false, attention: false,
  createdAt: "2026-01-01T00:00:00Z", usage: null, endedAt: null,
  counts: { done: 0, total: 1 }, origin, tasks: [],
})
const supervisor = (threadId: string, ageMs = 600 * MINUTE): ThreadSummary => ({ ...thread(threadId, ageMs), isSupervisor: true, harnessSessionId: `pi-${threadId}` })
const markOf = (title: string) => within(screen.getByRole("button", { name: `Archive ${title}` }).closest("li")!).queryByRole("img", { name: /^Supervisor/ })?.getAttribute("aria-label")

it("shows an idle supervisor by the work of its waves, found by either id, and one without work as before", async () => {
  api.threads = ["builds", "reviews", "merges", "both", "rests"].map((id) => supervisor(id))
  api.waves = [wave("pi-builds", "building"), wave("reviews", "reviewing"), wave("pi-merges", "merging"), wave("pi-both", "merging"), wave("pi-both", "orchestrating"),
    wave("pi-rests", "queued"), wave("pi-rests", "building", false), wave("pi-rests", "merged"), wave(null, "building")]
  await renderInbox(["builds", "reviews", "merges", "both"])
  expect(within(screen.getByRole("region", { name: "Running" })).getAllByRole("button", { name: /^Archive / })).toHaveLength(4)
  expect(["builds", "reviews", "merges", "both"].map(markOf)).toEqual(
    ["Supervisor, Running waves", "Supervisor, Merging waves", "Supervisor, Merging waves", "Supervisor, Running and merging"])
  expect(api.factory.mock.calls).toEqual([["waves.list", { parts: ["waveRows"] }]])
})

it("keeps a supervisor that waits or failed under Needs you while its waves run", async () => {
  api.threads = [{ ...supervisor("asking"), status: "waiting" }, { ...supervisor("broken"), status: "failed" }]
  api.waves = [wave("pi-asking", "building"), wave("pi-broken", "merging")]
  await renderInbox(["asking", "broken"])
  await waitFor(() => expect(api.factory).toHaveBeenCalled())
  await act(async () => {})
  expect(screen.queryByRole("region", { name: "Running" })).toBeNull()
  expect(["asking", "broken"].map(markOf)).toEqual(["Supervisor, Waits for your answer", "Supervisor, Failed"])
})

it("asks the factory for nothing while no listed session started a wave", async () => {
  api.threads = [thread("plain", MINUTE), { ...supervisor("shelved"), archived: true }]
  await renderInbox(["plain"])
  expect(api.factory).not.toHaveBeenCalled()
})

it("asks before it archives a session with unmerged work, and archives it only once confirmed", async () => {
  api.threads = [thread("parked", 3000 * MINUTE)]
  api.unmerged = ["parked"]
  api.archive.mockImplementation(async () => { api.threads = [thread("parked", 3000 * MINUTE, true)] })
  await renderInbox(["parked"])
  await archiveCard("parked")
  await screen.findByText(/has unmerged changes/)
  expect(cards()).toEqual(["parked"])
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Cancel" })) })
  expect(api.archive).not.toHaveBeenCalled()
  expect(cards()).toEqual(["parked"])

  await archiveCard("parked")
  await act(async () => { fireEvent.click(await screen.findByRole("button", { name: "Archive" })) })
  await waitFor(() => expect(api.archive).toHaveBeenCalledWith("parked", true))
  await waitFor(() => expect(cards()).toEqual([]))
})

it.each([
  { state: "reviewing" as const, failure: null, isCalledOff: true },
  { state: "landing" as const, failure: null, isCalledOff: false },
  { state: "reviewing" as const, failure: new Error("Engine unavailable"), isCalledOff: false },
])("names the review and merge an archive calls off: $state, read failure $failure", async ({ state, failure, isCalledOff }) => {
  api.workspaceFailure = failure
  api.threads = [thread("busy", MINUTE)]
  api.unmerged = ["busy"]
  api.workspaces = { busy: openWorkspace({ state }) }
  await renderInbox(["busy"])
  await archiveCard("busy")
  const question = await screen.findByText(/has unmerged changes/)
  expect(question.textContent?.includes("Its review and merge are called off.")).toBe(isCalledOff)
})

it("asks about work that became unmerged after the list was read, and brings the row back on Cancel", async () => {
  api.threads = [thread("fresh", MINUTE)]
  await renderInbox(["fresh"])
  api.unmerged = ["fresh"]
  await archiveCard("fresh")
  await act(async () => { fireEvent.click(await screen.findByRole("button", { name: "Cancel" })) })
  await waitFor(() => expect(cards()).toEqual(["fresh"]))
  expect(api.archive).not.toHaveBeenCalled()
})

it("archives without a question when the check for unmerged work fails", async () => {
  api.threads = [thread("plain", MINUTE)]
  await renderInbox(["plain"])
  api.unmergedFailure = new Error("Engine unavailable")
  await archiveCard("plain")
  await waitFor(() => expect(api.archive).toHaveBeenCalledWith("plain", true))
  expect(screen.queryByText(/has unmerged changes/)).toBeNull()
})

it.each(["fails", "hangs"])("goes by the last known answer when the check for unmerged work %s", async (problem) => {
  api.threads = [thread("parked", 3000 * MINUTE)]
  api.unmerged = ["parked"]
  await renderInbox(["parked"])
  if (problem === "fails") api.unmergedFailure = new Error("Engine unavailable")
  else {
    api.unmergedHangs = true
    const limit = new AbortController()
    vi.spyOn(AbortSignal, "timeout").mockReturnValueOnce(limit.signal)
    setTimeout(() => limit.abort(new Error("Too slow")), 20)
  }
  await archiveCard("parked")
  await screen.findByText(/has unmerged changes/)
  expect(api.archive).not.toHaveBeenCalled()
})

it("holds the order while the pointer is over the list, and applies it once it leaves", async () => {
  api.threads = [thread("first", MINUTE), thread("second", 2 * MINUTE)]
  await renderInbox(["first", "second"])
  const inbox = screen.getByRole("region", { name: "Inbox" })
  fireEvent.pointerEnter(inbox)

  api.threads = [thread("new", 0), thread("first", MINUTE), { ...thread("second", 2 * MINUTE), status: "waiting" }]
  await act(async () => { sessionRowsResource.invalidate() })
  await waitFor(() => expect(screen.getByRole("img", { name: "Waits for your answer" })).toBeInTheDocument())
  expect(cards()).toEqual(["first", "second", "new"])

  fireEvent.pointerLeave(inbox)
  expect(cards()).toEqual(["second", "new", "first"])
})

it("gives the stepping keys the order the sidebar shows", async () => {
  api.threads = [thread("recent", MINUTE), thread("second", 5 * MINUTE), thread("past", 600 * MINUTE), thread("shelved", MINUTE, true),
    { ...thread("kept", 600 * MINUTE), pinned: true }, { ...thread("asking", 600 * MINUTE), status: "waiting" }, thread("unmerged", 601 * MINUTE)]
  api.unmerged = ["unmerged"]
  await renderInbox(["asking", "kept", "recent", "second", "unmerged"])
  expect((await inboxOrder()).map((row) => row.key)).toEqual(cards())
})
