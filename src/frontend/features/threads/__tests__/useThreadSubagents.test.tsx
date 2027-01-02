// The list of a thread's subagents: read fast only while one can change, and at once when a spawn call starts or ends.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, renderHook } from "@testing-library/react"
import type { Subagent, ThreadItem } from "@/lib/domain/threads"
import { useThreadSubagents } from "../useThreadSubagents"

const thread = vi.hoisted(() => ({ status: "running", items: [] as ThreadItem[] }))
const readThreadSubagents = vi.hoisted(() => vi.fn<() => Promise<Subagent[]>>())
vi.mock("@/features/threads/useThread", () => ({
  useThreadSelector: (_threadId: string, select: (state: unknown) => unknown) =>
    select({ summary: { status: thread.status }, thread: { transcript: { items: thread.items } } }),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  readThreadSubagents,
}))

const SPAWN = "mcp__gigachad__spawn_subagent"
const RUNNING: Subagent = { id: "s1", title: "Look", model: "m", state: "running", createdAt: "2027-01-01T00:00:00Z", endedAt: null, error: null }
const QUIET_READS_PER_MINUTE = 2
const FAST_READS_PER_MINUTE = 20

function call(toolName: string, args: Record<string, string> = {}): ThreadItem {
  return { kind: "toolCall", itemId: "i1", callId: "c1", toolName, args }
}

const ended = (item: ThreadItem): ThreadItem => ({ ...item, result: { content: "", isError: false, images: [] } }) as ThreadItem

/** Each test reads a thread of its own, as its list is shared by id. */
let threadCount = 0

async function mountList() {
  threadCount += 1
  const threadId = `t${threadCount}`
  const view = renderHook(() => useThreadSubagents(threadId))
  await act(() => vi.advanceTimersByTimeAsync(0))
  return view
}

beforeEach(() => {
  vi.useFakeTimers()
  thread.status = "running"
  thread.items = []
  readThreadSubagents.mockReset().mockResolvedValue([])
})

afterEach(() => { vi.useRealTimers() })

describe("useThreadSubagents", () => {
  it.each([
    ["a running turn without a spawn call", [], [], QUIET_READS_PER_MINUTE],
    ["an ended spawn call", [ended(call(SPAWN))], [], QUIET_READS_PER_MINUTE],
    ["the factory's tool of that name", [call("mcp__factory__spawn_subagent")], [], QUIET_READS_PER_MINUTE],
    ["an open spawn call", [call(SPAWN)], [], FAST_READS_PER_MINUTE],
    ["an open script that spawns", [call("codemode", { code: `await tools.${SPAWN}({})` })], [], FAST_READS_PER_MINUTE],
    ["a subagent at work", [], [RUNNING], FAST_READS_PER_MINUTE],
  ])("paces its reads for %s", async (_case, items, listed, readsPerMinute) => {
    thread.items = items
    readThreadSubagents.mockResolvedValue(listed)
    await mountList()
    readThreadSubagents.mockClear()
    await act(() => vi.advanceTimersByTimeAsync(60_000))
    expect(readThreadSubagents).toHaveBeenCalledTimes(readsPerMinute)
  })

  it("shows at once a subagent of a call that started and ended between two renders", async () => {
    const { result, rerender } = await mountList()
    readThreadSubagents.mockResolvedValue([RUNNING])
    thread.items = [ended(call(SPAWN))]
    rerender()
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(result.current).toEqual([RUNNING])
  })

  it("reads again when a call ends while a read from before is under way", async () => {
    thread.items = [call(SPAWN)]
    const early = Promise.withResolvers<Subagent[]>()
    readThreadSubagents.mockReturnValueOnce(early.promise)
    const { result, rerender } = await mountList()

    readThreadSubagents.mockResolvedValue([RUNNING])
    thread.items = [ended(call(SPAWN))]
    rerender()
    await act(async () => early.resolve([]))
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(result.current).toEqual([RUNNING])
  })
})
