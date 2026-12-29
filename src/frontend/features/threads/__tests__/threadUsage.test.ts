// A thread's usage sums as its readouts show them: ended turns added once, also around reads, rereads and reconnects.
import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeAll, beforeEach, describe, expect, it, onTestFinished, vi } from "vitest"
import {
  addThread, holdAnswers, installFakeThreadBackend, resetFakeThreadBackend, socket, threadReads, type FakeThread,
} from "@/__tests__/threadBackend"
import { liveThread } from "@/lib/client"
import type { ThreadUsage, TurnResult } from "@/lib/domain/threads"
import { useThreadUsage } from "../threadUsage"

const THREAD = "t1"
const READ_USAGE: ThreadUsage = { inputTokens: 100, outputTokens: 10, cacheReadTokens: 50, cacheWriteTokens: 5, costUsd: null }
const TURN_USAGE: ThreadUsage = { inputTokens: 1, outputTokens: 2, cacheReadTokens: 3, cacheWriteTokens: 4, costUsd: 0.5 }
const SUMMED_USAGE: ThreadUsage = { inputTokens: 101, outputTokens: 12, cacheReadTokens: 53, cacheWriteTokens: 9, costUsd: 0.5 }
const COMPLETED: TurnResult = { status: "completed", usage: TURN_USAGE }

let thread: FakeThread

beforeAll(() => installFakeThreadBackend())

beforeEach(() => {
  resetFakeThreadBackend()
  thread = addThread(THREAD, { usage: READ_USAGE })
})

const mountReadout = () => renderHook(() => useThreadUsage(THREAD))
const usageReadCount = () => threadReads("/usage").length
const endTurn = (result: TurnResult) => socket().emit(THREAD, { type: "turn.ended", turn: "t2", result })
const waitForLoad = () => waitFor(() => expect(liveThread(THREAD).store.get().isLoaded).toBe(true))

async function mountLoadedReadout() {
  const readout = mountReadout()
  socket()
  await waitForLoad()
  await waitFor(() => expect(readout.result.current.usage).toEqual(READ_USAGE))
  return readout
}

describe("useThreadUsage", () => {
  it("adds a completed turn once with two readouts mounted, without a further request", async () => {
    const first = await mountLoadedReadout()
    const second = mountReadout()
    await waitFor(() => expect(usageReadCount()).toBe(2))
    await act(async () => { await new Promise((resolve) => setTimeout(resolve)) })

    endTurn(COMPLETED)

    expect(first.result.current.usage).toEqual(SUMMED_USAGE)
    expect(second.result.current.usage).toEqual(SUMMED_USAGE)
    // The turn's batch is applied too: nothing reads the sums on it
    await waitFor(() => expect(liveThread(THREAD).store.get().revision).toBe(2))
    expect(usageReadCount()).toBe(2)
  })

  it.each<[string, TurnResult]>([
    ["an interrupted turn", { status: "interrupted" }],
    ["a failed turn", { status: "failed", reason: "error", message: "boom" }],
    ["a completed turn without usage", { status: "completed", usage: null }],
  ])("keeps the sums on %s", async (_name, result) => {
    const readout = await mountLoadedReadout()

    endTurn(result)

    await waitFor(() => expect(liveThread(THREAD).store.get().revision).toBe(2))
    expect(readout.result.current.usage).toEqual(READ_USAGE)
    expect(usageReadCount()).toBe(1)
  })

  it("ends in the backend's sums when a turn ends while the first read is under way", async () => {
    const releaseAnswer = holdAnswers("GET /usage")
    const readout = mountReadout()
    socket()
    await waitFor(() => expect(usageReadCount()).toBe(1))

    thread.usage = SUMMED_USAGE
    endTurn(COMPLETED)
    expect(readout.result.current.usage).toBeNull()
    releaseAnswer()

    await waitFor(() => expect(readout.result.current.usage).toEqual(SUMMED_USAGE))
    expect(usageReadCount()).toBe(2)
  })

  it("does not add a turn that ended during a reload to the sums read after it", async () => {
    const readout = await mountLoadedReadout()
    thread.usage = SUMMED_USAGE

    let reread = Promise.resolve()
    act(() => { reread = liveThread(THREAD).reread() })
    endTurn(COMPLETED)
    await act(() => reread)

    await waitFor(() => expect(usageReadCount()).toBe(2))
    await waitFor(() => expect(liveThread(THREAD).store.get().revision).toBeGreaterThan(1))
    expect(readout.result.current.usage).toEqual(SUMMED_USAGE)
  })

  it("reads the sums again after a reread of the thread", async () => {
    const readout = await mountLoadedReadout()
    const usageAfterRewind = { ...READ_USAGE, inputTokens: 40 }
    thread.usage = usageAfterRewind

    await act(() => liveThread(THREAD).reread())

    await waitFor(() => expect(readout.result.current.usage).toEqual(usageAfterRewind))
    expect(usageReadCount()).toBe(2)
  })

  it("does not count a turn replayed after a reconnect twice when a read already holds it", async () => {
    const readout = await mountLoadedReadout()
    socket().emit(THREAD, { type: "turn.started", turn: "t2" })
    const dropped = socket()
    // The page reconnects after a delay: its timer waits until the other readout's read is in
    vi.useFakeTimers({ toFake: ["setTimeout"] })
    onTestFinished(() => { vi.useRealTimers() })
    dropped.drop()
    thread.usage = SUMMED_USAGE
    mountReadout()
    await vi.waitFor(() => expect(readout.result.current.usage).toEqual(SUMMED_USAGE))
    act(() => { vi.runOnlyPendingTimers() })
    vi.useRealTimers()
    expect(socket()).not.toBe(dropped)
    endTurn(COMPLETED)

    await waitFor(() => expect(usageReadCount()).toBe(3))
    await waitFor(() => expect(liveThread(THREAD).store.get().revision).toBe(2))
    expect(readout.result.current.usage).toEqual(SUMMED_USAGE)
  })
})
