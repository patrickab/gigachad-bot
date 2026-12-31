// The news of a session: unread reports, until the user closes them.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { resetResources } from "@/lib/client"
import type { SessionLogEntry } from "@/lib/domain/threads"
import { News } from "../session-page/News"

const NOW = "2026-01-02T12:00:00Z"
const reportAt = (at: string, status: string): SessionLogEntry => ({ at, status, done: "", answeredAt: null, topic: "" })
const EARLIER = reportAt("2026-01-02T10:00:00Z", "Built while away")
const world = vi.hoisted(() => ({ seen: [] as string[], isRefused: false }))
vi.mock("@/lib/client/api/threads", async (importOriginal) => ({ ...await importOriginal<object>(), fetchBriefings: () => Promise.resolve({}) }))
vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<object>(),
  markReportsSeen: (_threadId: string, until: string) => {
    if (world.isRefused) return Promise.reject(new Error("Offline"))
    world.seen.push(until)
    return Promise.resolve()
  },
}))

const pass = (milliseconds: number) => act(async () => { await vi.advanceTimersByTimeAsync(milliseconds) })

beforeEach(() => {
  vi.useFakeTimers({ now: new Date(NOW) })
  Object.assign(world, { seen: [], isRefused: false })
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  resetResources()
})

it("news waits until closed, which marks it as seen", async () => {
  render(<News threadId="t1" reports={[EARLIER]} />)
  await pass(0)
  expect(screen.queryByText("Built while away")).not.toBeNull()

  fireEvent.click(screen.getByRole("button", { name: "Close the news" }))
  await pass(0)
  expect(screen.queryByText("Built while away")).toBeNull()
  expect(world.seen).toEqual([EARLIER.at])
})

it("news that could not be closed comes back with the reason", async () => {
  world.isRefused = true
  render(<News threadId="t1" reports={[EARLIER]} />)
  await pass(0)
  fireEvent.click(screen.getByRole("button", { name: "Close the news" }))
  await pass(0)
  expect(screen.queryByText("Built while away")).not.toBeNull()
  expect(screen.queryByText("Offline")).not.toBeNull()
})

it("every report is one line, whose details unfold where it has any", async () => {
  vi.useRealTimers()
  render(<News threadId="t1" reports={[{ ...reportAt(NOW, "Tests are faster"), done: "127 s instead of 204 s" }, EARLIER]} />)
  expect(screen.queryByText("127 s instead of 204 s")).toBeNull()
  expect(screen.queryByRole("button", { name: "Details of Built while away" })).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "Details of Tests are faster" }))
  expect(await screen.findByText("127 s instead of 204 s")).toBeTruthy()
})
