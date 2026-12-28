// Tests of `hooks/usePolling`: one load at a time, and the abort on unmount.
// The pause while the page is hidden is covered by `features/factory/__tests__/useTaskTimeline.test.ts`.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { usePolling } from "@/hooks/usePolling"

const INTERVAL_MS = 1_000

const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })

function showPage(isVisible: boolean) {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(isVisible ? "visible" : "hidden")
  vi.spyOn(document, "hidden", "get").mockReturnValue(!isVisible)
  act(() => { document.dispatchEvent(new Event("visibilitychange")) })
}

beforeEach(() => { vi.useFakeTimers() })

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe("usePolling", () => {
  it("starts no load while one is running, and polls on once it settled", async () => {
    let finishLoad = () => {}
    const load = vi.fn(() => new Promise<void>((resolve) => { finishLoad = resolve }))
    renderHook(() => usePolling(load, { intervalMs: INTERVAL_MS, refreshOnFocus: true }))
    await advance(3 * INTERVAL_MS)
    act(() => { window.dispatchEvent(new Event("focus")) })
    expect(load).toHaveBeenCalledTimes(1)

    finishLoad()
    await advance(INTERVAL_MS)
    expect(load).toHaveBeenCalledTimes(2)
  })

  it("waits an interval after activation without `runsOnActivation`, but runs at once when the page shows again", async () => {
    const load = vi.fn(async () => {})
    const hook = renderHook(({ active }) => usePolling(load, { intervalMs: INTERVAL_MS, active, runsOnActivation: false }), { initialProps: { active: true } })
    await advance(INTERVAL_MS - 1)
    expect(load).not.toHaveBeenCalled()
    await advance(1)
    expect(load).toHaveBeenCalledTimes(1)

    showPage(false)
    showPage(true)
    expect(load).toHaveBeenCalledTimes(2)

    hook.rerender({ active: false })
    hook.rerender({ active: true })
    expect(load).toHaveBeenCalledTimes(2)
  })

  it("aborts the running load on unmount and loads no more", async () => {
    const load = vi.fn<(signal: AbortSignal) => Promise<void>>(async () => {})
    const { unmount } = renderHook(() => usePolling(load, { intervalMs: INTERVAL_MS }))
    const [signal] = load.mock.calls[0]
    expect(signal.aborted).toBe(false)

    unmount()
    expect(signal.aborted).toBe(true)
    await advance(3 * INTERVAL_MS)
    expect(load).toHaveBeenCalledTimes(1)
  })
})
