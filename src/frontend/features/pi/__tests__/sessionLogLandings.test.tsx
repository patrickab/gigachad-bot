// The session log asks for what landed under every id of its session, also those known only later.
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { OpenItemProvider } from "@/components/ui/snap-view/SnapContent"
import { showOverview, shownOverviews } from "../session-page/shownOverviews"
import { SessionLog } from "../session-page/SessionLog"

const work = vi.hoisted(() => ({ otherOwnIds: [] as string[] }))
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
  fetchSessionLog: () => Promise.resolve({ entries: [], decisions: [], topics: [] }),
  fetchThreadUsage: () => Promise.resolve(null),
  callFactory: (_action: string, { origins }: { origins: string[] }) => Promise.resolve({
    landings: origins.includes("imported") ? [{ at: "2026-01-02T10:00:00Z", repo: "/repo", title: "Landed under the imported id", text: "", commit: "abc", wave: null }] : [],
  }),
}))

afterEach(cleanup)

it("an id that arrives after the first read brings its landings at once", async () => {
  const { rerender } = render(<SessionLog threadId="t1" isShown />)
  await screen.findByText("Nothing done yet")

  work.otherOwnIds = ["imported"]
  rerender(<SessionLog threadId="t1" isShown />)
  fireEvent.click(await screen.findByText("1 landed"))
  expect(await screen.findByText(/Landed under the imported id/)).toBeTruthy()
})

it("opening the session in front leads from its overview to its chat", async () => {
  const onOpenItem = vi.fn()
  showOverview("t1")
  render(<OpenItemProvider value={onOpenItem}><SessionLog threadId="t1" isShown /></OpenItemProvider>)
  fireEvent.click(await screen.findByRole("button", { name: "Open the session" }))
  expect(onOpenItem).toHaveBeenCalledOnce()
  expect(shownOverviews.get().t1).toBeUndefined()
})
