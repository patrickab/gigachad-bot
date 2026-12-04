import { afterEach, describe, expect, it, vi } from "vitest"
import { act, renderHook } from "@testing-library/react"
import type { PiSessionEntries } from "@/lib/backend/api"

const api = vi.hoisted(() => ({ fetchPiSessionEntries: vi.fn<(id: string) => Promise<PiSessionEntries>>() }))
vi.mock("@/lib/backend/api", () => api)

import { useTaskSession } from "@/features/factory/useTaskSession"
import { TIMELINE_POLL_MS } from "@/features/factory/useTaskTimeline"

const entries = (count: number): PiSessionEntries => ({
  entries: Array.from({ length: count }, (_, index) => ({ id: `e${index}`, parentId: index ? `e${index - 1}` : null, timestamp: "2026-11-19T10:00:00.000Z", type: "label" })),
  leafId: `e${count - 1}`,
})

afterEach(() => {
  vi.useRealTimers()
  api.fetchPiSessionEntries.mockReset()
})

describe("useTaskSession", () => {
  it("keeps the transcript object while a poll reads the same entries, and replaces it when one is added", async () => {
    vi.useFakeTimers()
    api.fetchPiSessionEntries.mockImplementation(async () => entries(2))
    const hook = renderHook(() => useTaskSession("s1", "a", true))
    await act(async () => {})
    const first = hook.result.current.transcript
    expect(first).not.toBeNull()

    await act(async () => { await vi.advanceTimersByTimeAsync(2 * TIMELINE_POLL_MS) })
    expect(api.fetchPiSessionEntries).toHaveBeenCalledTimes(3)
    expect(hook.result.current.transcript).toBe(first)

    api.fetchPiSessionEntries.mockImplementation(async () => entries(3))
    await act(async () => { await vi.advanceTimersByTimeAsync(TIMELINE_POLL_MS) })
    expect(hook.result.current.transcript).not.toBe(first)
  })

  it("does not poll while the page is hidden and reads once when it shows again", async () => {
    vi.useFakeTimers()
    api.fetchPiSessionEntries.mockImplementation(async () => entries(1))
    const setVisibility = (state: "hidden" | "visible") => {
      Object.defineProperty(document, "visibilityState", { configurable: true, value: state })
      Object.defineProperty(document, "hidden", { configurable: true, value: state === "hidden" })
      document.dispatchEvent(new Event("visibilitychange"))
    }
    setVisibility("hidden")
    try {
      renderHook(() => useTaskSession("s1", "a", true))
      await act(async () => { await vi.advanceTimersByTimeAsync(5 * TIMELINE_POLL_MS) })
      expect(api.fetchPiSessionEntries).toHaveBeenCalledTimes(1)

      setVisibility("visible")
      await act(async () => {})
      expect(api.fetchPiSessionEntries).toHaveBeenCalledTimes(2)
    } finally {
      setVisibility("visible")
    }
  })
})
