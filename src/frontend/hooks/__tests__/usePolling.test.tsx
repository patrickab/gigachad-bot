// When a polled load runs: never twice at once, on activation and page visibility, after the first paint where a view asks for it, and not after unmount.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ReadsAfterFirstPaint } from "@/contexts/FirstPaintContext"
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
  it("runs at once, but under `ReadsAfterFirstPaint` only after the first paint", async () => {
    const beside = vi.fn(async () => {})
    const content = vi.fn(async () => {})
    renderHook(() => usePolling(beside, { intervalMs: INTERVAL_MS }), { wrapper: ReadsAfterFirstPaint })
    renderHook(() => usePolling(content, { intervalMs: INTERVAL_MS }))
    expect([beside, content].map((load) => load.mock.calls.length)).toEqual([0, 1])

    await advance(INTERVAL_MS - 1)
    expect(beside).toHaveBeenCalledTimes(1)
  })

  it("starts no load while one is running, and polls on once it settled", async () => {
    const running = Promise.withResolvers<void>()
    const load = vi.fn(() => running.promise)
    renderHook(() => usePolling(load, { intervalMs: INTERVAL_MS, refreshOnFocus: true }))
    await advance(3 * INTERVAL_MS)
    act(() => { window.dispatchEvent(new Event("focus")) })
    expect(load).toHaveBeenCalledTimes(1)

    running.resolve()
    await advance(INTERVAL_MS)
    expect(load).toHaveBeenCalledTimes(2)
  })

  it("polls on once the running load has hung for 15 s", async () => {
    const load = vi.fn(() => new Promise<void>(() => {}))
    renderHook(() => usePolling(load, { intervalMs: INTERVAL_MS }))
    await advance(14_999)
    expect(load).toHaveBeenCalledTimes(1)

    await advance(1)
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
