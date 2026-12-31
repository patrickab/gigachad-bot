// The news at the end of a session's chat: reports from while the user was elsewhere, until they close them.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { resetResources } from "@/lib/client"
import type { SessionLogEntry } from "@/lib/domain/threads"
import { WaitingInChat } from "../session-page/SessionOverview"

const NOW = "2026-01-02T12:00:00Z"
const reportAt = (at: string, status: string): SessionLogEntry => ({ at, status, done: "", answeredAt: null, topic: "" })
const EARLIER = reportAt("2026-01-02T10:00:00Z", "Built while away")
const world = vi.hoisted(() => ({ entries: [] as object[], isTabActive: true, seen: [] as string[], isRefused: false }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({ ...await importOriginal<object>(), useTabActive: () => world.isTabActive }))
vi.mock("@/features/threads/threadSessions", () => ({ useSessionRows: () => ({ rows: [], loading: false }), useThreadSessionStatus: () => ({}) }))
vi.mock("@/lib/client/api/threads", async (importOriginal) => ({ ...await importOriginal<object>(), fetchBriefings: () => Promise.resolve({ t1: { ...world.entries[0], openDecisions: 0 } }) }))
vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<object>(),
  fetchSessionLog: () => Promise.resolve({ entries: world.entries, decisions: [], topics: [] }),
  markReportsSeen: (_threadId: string, until: string) => {
    if (world.isRefused) return Promise.reject(new Error("Offline"))
    world.seen.push(until)
    return Promise.resolve()
  },
}))

const pass = (milliseconds: number) => act(async () => { await vi.advanceTimersByTimeAsync(milliseconds) })

beforeEach(() => {
  vi.useFakeTimers({ now: new Date(NOW) })
  Object.assign(world, { entries: [EARLIER], isTabActive: true, seen: [], isRefused: false })
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  resetResources()
})

it("news from before the user came waits until closed, which marks it as seen", async () => {
  render(<WaitingInChat threadId="t1" brainstormRef={{ repo: "/repo", store: "/repo" }} sentCount={0} />)
  await pass(0)
  expect(screen.queryByText("Built while away")).not.toBeNull()

  fireEvent.click(screen.getByRole("button", { name: "Close the news" }))
  await pass(0)
  expect(screen.queryByText("Built while away")).toBeNull()
  expect(world.seen).toEqual([EARLIER.at])
})

it("news that could not be closed comes back with the reason", async () => {
  world.isRefused = true
  render(<WaitingInChat threadId="t1" brainstormRef={{ repo: "/repo", store: "/repo" }} sentCount={0} />)
  await pass(0)
  fireEvent.click(screen.getByRole("button", { name: "Close the news" }))
  await pass(0)
  expect(screen.queryByText("Built while away")).not.toBeNull()
  expect(screen.queryByText("Offline")).not.toBeNull()
})

it("a report that arrives under the user's eyes waits only once they come back", async () => {
  world.entries = [reportAt("2026-01-02T12:00:30Z", "Just reported")]
  const { rerender } = render(<WaitingInChat threadId="t1" brainstormRef={{ repo: "/repo", store: "/repo" }} sentCount={0} />)
  await pass(60_000)
  expect(screen.queryByText("Just reported")).toBeNull()

  world.isTabActive = false
  rerender(<WaitingInChat threadId="t1" brainstormRef={{ repo: "/repo", store: "/repo" }} sentCount={0} />)
  world.isTabActive = true
  rerender(<WaitingInChat threadId="t1" brainstormRef={{ repo: "/repo", store: "/repo" }} sentCount={0} />)
  await pass(0)
  expect(screen.queryByText("Just reported")).not.toBeNull()
})
