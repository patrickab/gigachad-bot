// Component tests of `SessionInbox` against a faked backend API (`@/lib/client/api`); no socket ever opens.
import { afterEach, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { TabContext, type Tab } from "@/contexts/TabContext"
import { resetResources, sessionRowList } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"
import { SessionInbox } from "../SessionInbox"

const MINUTE = 60_000
const api = vi.hoisted(() => ({ threads: [] as ThreadSummary[], archive: vi.fn<(threadId: string, archived: boolean) => Promise<void>>() }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchThreads: async () => api.threads,
  fetchPiRepositories: async () => [],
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
  api.archive.mockReset()
})

it("lists the sessions of the last hour and older ones waiting for the user, none archived, newest first, and opens a picked one", async () => {
  api.threads = [thread("older", 59 * MINUTE), thread("past", 61 * MINUTE), thread("shelved", MINUTE, true), thread("newer", 5 * MINUTE),
    { ...thread("asking", 300 * MINUTE), status: "waiting" }, { ...thread("shelved question", 300 * MINUTE, true), status: "waiting" }]
  const { onOpenItem } = await renderInbox(["newer", "older", "asking"])
  fireEvent.click(screen.getByRole("button", { name: /older.*59m/ }))
  expect(onOpenItem).toHaveBeenCalledWith({ kind: "pi", path: "proj", projectSlug: null, pi: { threadId: "older", repo: "/git/proj" } })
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
