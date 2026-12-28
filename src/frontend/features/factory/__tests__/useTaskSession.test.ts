import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, renderHook } from "@testing-library/react"
import { RUNNING_FALLBACK_MS } from "@/hooks/useFactoryNotices"
import { NOTICE_REST_MS, type FactoryTopic, type LegacySessionItems } from "@/lib/client"

const api = vi.hoisted(() => ({ fetchLegacySessionItems: vi.fn<(id: string) => Promise<LegacySessionItems>>() }))
vi.mock("@/lib/client/api", () => api)

import { useTaskSession } from "@/features/factory/useTaskSession"
import { sendNotice, stubNoticeSocket } from "@/__tests__/fakeNoticeSocket"

const MINUTES_MS = 5 * 60_000

const read = (count: number, complete = true): LegacySessionItems => ({
  items: Array.from({ length: count }, (_, index) => ({ kind: "assistant" as const, itemId: `e${index}`, text: `answer ${index}` })),
  complete,
})

const advance = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))

/** A notice after the rest that follows a read. */
async function notify(topics: FactoryTopic[] = ["session:s1"]) {
  await advance(NOTICE_REST_MS)
  act(() => sendNotice(topics))
  await advance(0)
}

interface SessionProps {
  sessionId?: string
  running?: boolean
  isShown?: boolean
}

async function mountSession(initialProps: SessionProps = {}) {
  const hook = renderHook(({ sessionId = "s1", running = false, isShown }: SessionProps) => useTaskSession(sessionId, running, isShown), { initialProps })
  await advance(0)
  return hook
}

beforeEach(() => {
  vi.useFakeTimers()
  stubNoticeSocket()
  api.fetchLegacySessionItems.mockReset().mockImplementation(async () => read(1))
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("useTaskSession", () => {
  it("shows the session's legacy items as a settled transcript", async () => {
    api.fetchLegacySessionItems.mockImplementation(async () => read(2))
    const hook = await mountSession()
    expect(api.fetchLegacySessionItems).toHaveBeenCalledWith("s1")
    expect(hook.result.current.transcript).toEqual({ items: read(2).items, streaming: null, status: "idle", dialog: null })
  })

  it("reads again on a notice of its session and not on one of another", async () => {
    const hook = await mountSession()
    api.fetchLegacySessionItems.mockImplementation(async () => read(2))
    await notify(["session:s2", "task:t1"])
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(1)

    await notify()
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(2)
    expect(hook.result.current.transcript?.items).toHaveLength(2)
  })

  it("reads a running agent without notices only at the fallback, and a finished one never", async () => {
    const hook = await mountSession({ running: true })
    await advance(RUNNING_FALLBACK_MS - 1)
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(1)
    await advance(1)
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(2)

    hook.rerender({ running: false })
    await advance(MINUTES_MS)
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(2)
  })

  it("reads a session whose id is known only after mount, and never the empty id", async () => {
    const hook = await mountSession({ sessionId: "", running: true })
    await advance(MINUTES_MS)
    expect(api.fetchLegacySessionItems).not.toHaveBeenCalled()

    hook.rerender({ sessionId: "s1", running: true })
    await advance(0)
    expect(api.fetchLegacySessionItems.mock.calls).toEqual([["s1"]])
    expect(hook.result.current.transcript?.items).toHaveLength(1)
  })

  it("shows nothing of the former session once the id changes, not even its read still under way", async () => {
    const hook = await mountSession()
    let answerFormer: (items: LegacySessionItems) => void = () => {}
    let answerNew: (items: LegacySessionItems) => void = () => {}
    api.fetchLegacySessionItems.mockImplementation((id) => new Promise((resolve) => {
      if (id === "s1") answerFormer = resolve
      else answerNew = resolve
    }))
    await notify()
    expect(hook.result.current.transcript?.items).toHaveLength(1)

    hook.rerender({ sessionId: "s2" })
    expect(hook.result.current).toEqual({ transcript: null, error: "" })
    answerFormer(read(3))
    await advance(0)
    expect(hook.result.current.transcript).toBeNull()

    answerNew(read(2))
    await advance(0)
    expect(hook.result.current.transcript?.items).toHaveLength(2)
  })

  it("reads nothing while its pane is not shown, and once when it shows again", async () => {
    const hook = await mountSession({ running: true })
    hook.rerender({ running: true, isShown: false })
    api.fetchLegacySessionItems.mockImplementation(async () => read(2))
    await notify()
    await advance(MINUTES_MS)
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(1)
    expect(hook.result.current.transcript?.items).toHaveLength(1)

    hook.rerender({ running: true, isShown: true })
    await advance(0)
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(2)
    expect(hook.result.current.transcript?.items).toHaveLength(2)
  })

  it("keeps the transcript object while a read answers the same items, and replaces it when one is added or the read completes", async () => {
    api.fetchLegacySessionItems.mockImplementation(async () => read(2, false))
    const hook = await mountSession()
    const first = hook.result.current.transcript
    expect(first).not.toBeNull()

    await notify()
    expect(api.fetchLegacySessionItems).toHaveBeenCalledTimes(2)
    expect(hook.result.current.transcript).toBe(first)

    api.fetchLegacySessionItems.mockImplementation(async () => read(2, true))
    await notify()
    const completed = hook.result.current.transcript
    expect(completed).not.toBe(first)

    api.fetchLegacySessionItems.mockImplementation(async () => read(3, true))
    await notify()
    expect(hook.result.current.transcript).not.toBe(completed)
    expect(hook.result.current.transcript?.items).toHaveLength(3)
  })

  it("replaces the transcript when a tool result fills an existing call item", async () => {
    const call = { kind: "toolCall" as const, itemId: "c1", callId: "c1", toolName: "submit_verdict", args: {} }
    api.fetchLegacySessionItems.mockImplementation(async () => ({ items: [call], complete: true }))
    const hook = await mountSession()
    const first = hook.result.current.transcript

    const answered = { ...call, result: { content: "approved", isError: false, images: [] } }
    api.fetchLegacySessionItems.mockImplementation(async () => ({ items: [answered], complete: true }))
    await notify()
    expect(hook.result.current.transcript).not.toBe(first)
    expect(hook.result.current.transcript?.items).toEqual([answered])
  })

  it("keeps the transcript and reports a failed read, the next read clears the error", async () => {
    const hook = await mountSession()
    const first = hook.result.current.transcript

    api.fetchLegacySessionItems.mockRejectedValueOnce(new Error("gone"))
    await notify()
    expect(hook.result.current.error).toBe("gone")
    expect(hook.result.current.transcript).toBe(first)

    await notify()
    expect(hook.result.current.error).toBe("")
  })
})
