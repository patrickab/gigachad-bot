// Component tests of `SessionInbox` against a faked backend API (`@/lib/client/api`); no socket ever opens.
import { afterEach, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { TabContext, type Tab } from "@/contexts/TabContext"
import { markThreadRead, resetResources, sessionRowList, threadWorkspaceResource } from "@/lib/client"
import type { ThreadSummary, ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"
import { SessionInbox } from "../SessionInbox"

const MINUTE = 60_000
const api = vi.hoisted(() => ({ threads: [] as ThreadSummary[], workspaces: {} as Record<string, ThreadWorkspace>, archive: vi.fn<(threadId: string, archived: boolean) => Promise<void>>() }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchThreads: async () => api.threads,
  fetchPiRepositories: async () => [],
  readThreadWorkspace: async (threadId: string): Promise<ThreadWorkspaceState> => ({ workspace: api.workspaces[threadId] ?? null, preview: null }),
  archiveThread: (threadId: string, archived: boolean) => api.archive(threadId, archived),
}))
vi.stubGlobal("WebSocket", class { static OPEN = 1; readyState = 0; send() {} close() {} })

function thread(threadId: string, ageMs: number, archived = false): ThreadSummary {
  const at = new Date(Date.now() - ageMs).toISOString()
  return {
    threadId, title: threadId, cwd: "/git/proj", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: at, updatedAt: at, status: "idle", archived, pinned: false, isReadOnly: false, parentThreadId: null, imported: null,
  }
}

const TAB: Tab = { id: "tab", chatId: "chat", historyFile: null, title: null, config: {} as Tab["config"], projectSlug: null, workspaceItem: { kind: "pi", path: "proj", projectSlug: null, pi: { threadId: "front", repo: "/git/proj" } }, itemHidden: false }
const cards = () => screen.queryAllByRole("button", { name: /^Archive / }).map((button) => button.getAttribute("aria-label")?.replace("Archive ", ""))

async function renderInbox(shown: string[]) {
  const onOpenItem = vi.fn()
  const dropItem = vi.fn()
  render(<TabContext.Provider value={{ tab: TAB, isActive: true, setModeLabel: vi.fn(), updateConfig: vi.fn(), hideItem: vi.fn(), dropItem, setWorkspaceItem: vi.fn(), setHistoryFile: vi.fn(), setTitle: vi.fn() }}>
    <SessionInbox onOpenItem={onOpenItem} />
  </TabContext.Provider>)
  await waitFor(() => expect(cards()).toEqual(shown))
  return { onOpenItem, dropItem }
}

const archiveCard = (title: string) => act(async () => { fireEvent.click(screen.getByRole("button", { name: `Archive ${title}` })) })

afterEach(() => {
  cleanup()
  resetResources()
  api.threads = []
  api.workspaces = {}
  api.archive.mockReset()
})

it("lists the sessions of the last hour and older ones waiting for the user, none archived, by what they need, and opens a picked one", async () => {
  api.threads = [thread("older", 59 * MINUTE), thread("past", 61 * MINUTE), thread("shelved", MINUTE, true), thread("newer", 5 * MINUTE),
    { ...thread("asking", 300 * MINUTE), status: "waiting" }, { ...thread("shelved question", 300 * MINUTE, true), status: "waiting" }]
  const { onOpenItem } = await renderInbox(["asking", "newer", "older"])
  fireEvent.click(screen.getByRole("button", { name: /older.*59m/ }))
  expect(onOpenItem).toHaveBeenCalledWith({ kind: "pi", path: "proj", projectSlug: null, pi: { threadId: "older", repo: "/git/proj" } })
})

it("keeps an unread session past the hour until it is read", async () => {
  api.threads = [thread("finished", 300 * MINUTE), thread("seen", 300 * MINUTE)]
  await renderInbox([])
  api.threads = [thread("finished", 90 * MINUTE), api.threads[1]]
  await act(async () => { sessionRowList().invalidate() })
  await waitFor(() => expect(cards()).toEqual(["finished"]))
  act(() => markThreadRead("finished"))
  expect(cards()).toEqual([])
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
  await act(async () => { sessionRowList().invalidate() })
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

const workspace = (state: ThreadWorkspace["state"], followUp: ThreadWorkspace["follow_up"] = null): ThreadWorkspace => ({
  id: "w", title: "Work", repo: "/git/proj", branch: "ws/work", target: "master", path: "/git/worktrees/proj/1",
  state, behind: 0, conflict: null, last_land: null, review: null, follow_up: followUp,
})

it("keeps a running session past the hour, and lists an older one whose merge began in its tab", async () => {
  api.threads = [{ ...thread("long call", 90 * MINUTE), status: "running" }, thread("old", 300 * MINUTE)]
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
    scheduled: workspace("open", { kind: "merge", attempt: null, waits_for: [] }),
  }
  await renderInbox(["broken", "asking", "working", "reviewed", "merged", "scheduled", "done"])
  const group = (name: string) => within(screen.getByRole("region", { name }))
  expect(group("Needs you").getAllByRole("img").map((dot) => dot.getAttribute("aria-label"))).toEqual(["Failed", "Waiting"])
  expect(group("Running").getAllByRole("img").map((dot) => dot.getAttribute("aria-label"))).toEqual(["Running", "Reviewing", "Merging", "Merge scheduled"])
  expect(group("Recent").getAllByRole("button", { name: /^Archive / })).toHaveLength(1)
})
