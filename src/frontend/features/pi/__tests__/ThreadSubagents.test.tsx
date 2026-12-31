// The list of a thread's subagents: one started right before the turn ended is read, though nothing is known to work.
import { expect, it, vi } from "vitest"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { Subagent } from "@/lib/domain/threads"
import { useThreadSubagents } from "../ThreadSubagents"

const thread = vi.hoisted(() => ({ isRunning: true }))
const readThreadSubagents = vi.hoisted(() => vi.fn<() => Promise<Subagent[]>>(async () => []))
vi.mock("@/features/threads/useThread", () => ({ useThreadSelector: () => thread.isRunning }))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  readThreadSubagents,
}))

it("shows a subagent that was started after the last read of a turn", async () => {
  const { result, rerender } = renderHook(() => useThreadSubagents("t1"))
  await waitFor(() => expect(readThreadSubagents).toHaveBeenCalledOnce())
  await act(async () => {})
  expect(result.current).toEqual([])

  const started: Subagent = { id: "s1", title: "Look", model: "m", state: "running", createdAt: "2027-01-01T00:00:00Z", endedAt: null, error: null }
  readThreadSubagents.mockResolvedValue([started])
  thread.isRunning = false
  rerender()
  await waitFor(() => expect(result.current).toEqual([started]))
})
