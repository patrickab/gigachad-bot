// The session log asks for what landed under every id of its session, also those known only later.
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { OpenItemProvider } from "@/components/ui/snap-view/SnapContent"
import { SessionLog } from "../session-page/SessionLog"
import { showOverview, shownOverviews } from "../session-page/shownOverviews"

const work = vi.hoisted(() => ({ otherOwnIds: [] as string[], entries: [] as object[], decisions: [] as object[] }))
vi.mock("../useThreadWork", () => ({
  useThreadWork: () => ({ origin: "t1", otherOwnIds: work.otherOwnIds, waves: [], brainstorm: null, activeAgents: [], cost: null, isRead: true, error: null }),
}))
vi.mock("@/features/threads/threadSessions", async (importOriginal) => ({
  ...await importOriginal<object>(),
  useSessionRows: () => ({ rows: [{ key: "t1", title: "Session", cwd: "/repo", updatedAt: "2026-01-02T10:00:00Z", pinned: false, thread: { threadId: "t1", cwd: "/repo", title: "Session" } }] }),
}))
vi.mock("@/features/threads/sessionCheckouts", () => ({ usePiRepositories: () => [], piSessionRepository: () => undefined }))
vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<object>(),
  fetchSessionLog: () => Promise.resolve({ entries: work.entries, decisions: work.decisions, topics: [] }),
  fetchThreadUsage: () => Promise.resolve(null),
  callFactory: (_action: string, { origins }: { origins: string[] }) => Promise.resolve({
    landings: origins.includes("imported") ? [{ at: "2026-01-02T10:00:00Z", repo: "/repo", title: "Landed under the imported id", text: "", commit: "abc", wave: null }] : [],
  }),
}))

afterEach(() => {
  cleanup()
  Object.assign(work, { otherOwnIds: [], entries: [], decisions: [] })
})

it("an id that arrives after the first read brings its landings at once", async () => {
  const { rerender } = render(<SessionLog threadId="t1" isShown />)
  await screen.findByText("Nothing done yet")

  work.otherOwnIds = ["imported"]
  rerender(<SessionLog threadId="t1" isShown />)
  fireEvent.click(await screen.findByText("History"))
  expect(await screen.findByText(/Landed under the imported id/)).toBeTruthy()
})

it("a landing unfolds to the reports that led to it", async () => {
  Object.assign(work, { otherOwnIds: ["imported"], entries: [{ at: "2026-01-02T09:00:00Z", status: "Built it", done: "", answeredAt: "2026-01-02T09:30:00Z", topic: "" }] })
  render(<SessionLog threadId="t1" isShown />)
  fireEvent.click(await screen.findByText("History"))
  expect(screen.queryByRole("button", { name: "1 report" })).toBeNull()
  fireEvent.click(await screen.findByText(/Landed under the imported id/))
  fireEvent.click(await screen.findByRole("button", { name: "1 report" }))
  expect(await screen.findByText("Built it")).toBeTruthy()
})

it("opens on the news alone, with what was read and landed behind the history", async () => {
  const report = { done: "", topic: "" }
  Object.assign(work, { otherOwnIds: ["imported"], entries: [
    { ...report, at: "2026-01-03T09:00:00Z", status: "Unread report", answeredAt: null },
    { ...report, at: "2026-01-02T09:00:00Z", status: "Read report", answeredAt: "2026-01-02T09:30:00Z" },
  ] })
  render(<SessionLog threadId="t1" isShown />)
  expect(await screen.findByText("Unread report")).toBeTruthy()
  expect(screen.getByText("History")).toBeTruthy()
  expect(screen.queryByText(/Landed under the imported id/)).toBeNull()
  expect(screen.queryByText("Nothing new")).toBeNull()
})

it("says that nothing is new when all of it was read", async () => {
  work.otherOwnIds = ["imported"]
  render(<SessionLog threadId="t1" isShown />)
  expect(await screen.findByText("Nothing new")).toBeTruthy()
})

it("opens the session from its log, on the chat below its overview", async () => {
  const onOpenItem = vi.fn()
  showOverview("t1")
  render(<OpenItemProvider value={onOpenItem}><SessionLog threadId="t1" isShown /></OpenItemProvider>)
  fireEvent.click(await screen.findByRole("button", { name: "Open the session" }))
  expect(onOpenItem).toHaveBeenCalledOnce()
  expect(shownOverviews.get().t1).toBeUndefined()
})

it("the log starts with what waits for an answer", async () => {
  work.decisions = [{ code: "D1", question: "Ship it?", background: "", options: [], recommendation: "", about: "", askedAt: "2026-01-02T10:00:00Z", answer: "", answeredAt: null, topic: "" }]
  render(<SessionLog threadId="t1" isShown />)
  expect(await screen.findByRole("article", { name: "D1 Ship it?" })).toBeTruthy()
  expect(screen.queryByText("Nothing done yet")).toBeNull()
})
