// Tests of a task's session transcript with the session read stubbed: when it is read, and when the transcript object changes.
// - The pause on a hidden page is tested in useTaskTimeline.test.ts: both hooks poll through `usePolling`
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, renderHook } from "@testing-library/react"
import type { LegacySessionItems } from "@/lib/client"

const api = vi.hoisted(() => ({ fetchLegacySessionItems: vi.fn<(id: string) => Promise<LegacySessionItems>>() }))
vi.mock("@/lib/client/api", () => api)

import { useTaskSession } from "@/features/factory/useTaskSession"
import { TIMELINE_POLL_MS } from "@/features/factory/useTaskTimeline"

const read = (count: number, complete = true): LegacySessionItems => ({
  items: Array.from({ length: count }, (_, index) => ({ kind: "assistant" as const, itemId: `e${index}`, text: `answer ${index}` })),
  complete,
})

afterEach(() => {
  vi.useRealTimers()
  api.fetchLegacySessionItems.mockReset()
})

describe("useTaskSession", () => {
  it("shows the session's legacy items as a settled transcript", async () => {
    api.fetchLegacySessionItems.mockImplementation(async () => read(2))
    const hook = renderHook(() => useTaskSession("s1", "a", false))
    await act(async () => {})
    expect(api.fetchLegacySessionItems).toHaveBeenCalledWith("s1")
    expect(hook.result.current.transcript).toEqual({ items: read(2).items, streaming: null, status: "idle", dialog: null })
  })

  it("reads again when the revision changes, and not otherwise while the task is stopped", async () => {
    vi.useFakeTimers()
    api.fetchLegacySessionItems.mockImplementation(async () => read(1))
    const hook = renderHook(({ revision }) => useTaskSession("s1", revision, false), { initialProps: { revision: "a" } })
    await act(async () => { await vi.advanceTimersByTimeAsync(3 * TIMELINE_POLL_MS) })
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(1)

    hook.rerender({ revision: "b" })
    await act(async () => {})
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(2)
  })

  it("reads a session whose id is known only after mount, and never the empty id", async () => {
    vi.useFakeTimers()
    api.fetchLegacySessionItems.mockImplementation(async () => read(1))
    const hook = renderHook(({ sessionId }) => useTaskSession(sessionId, "a", true), { initialProps: { sessionId: "" } })
    await act(async () => { await vi.advanceTimersByTimeAsync(2 * TIMELINE_POLL_MS) })
    expect(api.fetchLegacySessionItems).not.toHaveBeenCalled()

    hook.rerender({ sessionId: "s1" })
    await act(async () => {})
    expect(api.fetchLegacySessionItems.mock.calls).toEqual([["s1"]])
    expect(hook.result.current.transcript?.items).toHaveLength(1)
  })

  it("does not read a running session while it is not needed, and reads at once when it is needed again", async () => {
    vi.useFakeTimers()
    api.fetchLegacySessionItems.mockImplementation(async () => read(1))
    const hook = renderHook(({ revision, isNeeded }) => useTaskSession("s1", revision, true, isNeeded), {
      initialProps: { revision: "a", isNeeded: true },
    })
    await act(async () => {})

    hook.rerender({ revision: "b", isNeeded: false })
    await act(async () => { await vi.advanceTimersByTimeAsync(3 * TIMELINE_POLL_MS) })
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(1)

    api.fetchLegacySessionItems.mockImplementation(async () => read(2))
    hook.rerender({ revision: "b", isNeeded: true })
    await act(async () => {})
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(2)
    expect(hook.result.current.transcript?.items).toHaveLength(2)
  })

  it("keeps the transcript object while a poll reads the same items, and replaces it when one is added or the read completes", async () => {
    vi.useFakeTimers()
    api.fetchLegacySessionItems.mockImplementation(async () => read(2, false))
    const hook = renderHook(() => useTaskSession("s1", "a", true))
    await act(async () => {})
    const first = hook.result.current.transcript
    expect(first).not.toBeNull()

    await act(async () => { await vi.advanceTimersByTimeAsync(2 * TIMELINE_POLL_MS) })
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(3)
    expect(hook.result.current.transcript).toBe(first)

    api.fetchLegacySessionItems.mockImplementation(async () => read(2, true))
    await act(async () => { await vi.advanceTimersByTimeAsync(TIMELINE_POLL_MS) })
    const completed = hook.result.current.transcript
    expect(completed).not.toBe(first)

    api.fetchLegacySessionItems.mockImplementation(async () => read(3, true))
    await act(async () => { await vi.advanceTimersByTimeAsync(TIMELINE_POLL_MS) })
    expect(hook.result.current.transcript).not.toBe(completed)
    expect(hook.result.current.transcript?.items).toHaveLength(3)
  })

  it("replaces the transcript when a tool result fills an existing call item", async () => {
    vi.useFakeTimers()
    const call = { kind: "toolCall" as const, itemId: "c1", callId: "c1", toolName: "submit_verdict", args: {} }
    api.fetchLegacySessionItems.mockImplementation(async () => ({ items: [call], complete: true }))
    const hook = renderHook(() => useTaskSession("s1", "a", true))
    await act(async () => {})
    const first = hook.result.current.transcript

    const answered = { ...call, result: { content: "approved", isError: false, images: [] } }
    api.fetchLegacySessionItems.mockImplementation(async () => ({ items: [answered], complete: true }))
    await act(async () => { await vi.advanceTimersByTimeAsync(TIMELINE_POLL_MS) })
    expect(hook.result.current.transcript).not.toBe(first)
    expect(hook.result.current.transcript?.items).toEqual([answered])
  })

  it("keeps the transcript and reports a failed read, the next read clears the error", async () => {
    vi.useFakeTimers()
    api.fetchLegacySessionItems.mockImplementation(async () => read(1))
    const hook = renderHook(() => useTaskSession("s1", "a", true))
    await act(async () => {})
    const first = hook.result.current.transcript

    api.fetchLegacySessionItems.mockRejectedValueOnce(new Error("gone"))
    await act(async () => { await vi.advanceTimersByTimeAsync(TIMELINE_POLL_MS) })
    expect(hook.result.current.error).toBe("gone")
    expect(hook.result.current.transcript).toBe(first)

    await act(async () => { await vi.advanceTimersByTimeAsync(TIMELINE_POLL_MS) })
    expect(hook.result.current.error).toBe("")
  })
})
