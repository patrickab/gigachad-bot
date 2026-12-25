// Tests of the shared read of the open asks: how many reads its views cause, and what they keep showing.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { Ask } from "@/lib/domain/decisions"

const api = vi.hoisted(() => ({ listOpenAsks: vi.fn<() => Promise<Ask[]>>() }))
vi.mock("@/lib/client/api", () => ({ ...api, ApiError: class extends Error {} }))

import { useOpenAsks } from "@/hooks/useOpenAsks"

const POLL_MS = 10_000
const ask = (id: string): Ask => ({
  id, at: "2026-01-01T00:00:00Z", question: "Which store?", problem: "", implications: "",
  options: [], default: null, asker: { session: "s1" }, answer: null, delivery: null, deliveryError: null,
})

const pass = (milliseconds: number) => act(async () => { await vi.advanceTimersByTimeAsync(milliseconds) })

async function setPageVisibility(state: DocumentVisibilityState) {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(state)
  vi.spyOn(document, "hidden", "get").mockReturnValue(state === "hidden")
  act(() => { document.dispatchEvent(new Event("visibilitychange")) })
  await pass(0)
}

async function mountReader(isShown = true) {
  const reader = renderHook((props: { isShown: boolean }) => useOpenAsks(props), { initialProps: { isShown } })
  await pass(0)
  return reader
}

const idsOf = (reader: Awaited<ReturnType<typeof mountReader>>) => reader.result.current.asks.map(({ id }) => id)

beforeEach(() => {
  vi.useFakeTimers()
  api.listOpenAsks.mockReset().mockResolvedValue([ask("a1")])
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.useRealTimers()
})

describe("useOpenAsks", () => {
  it("reads once per interval for two mounted readers", async () => {
    const first = await mountReader()
    const second = await mountReader()
    api.listOpenAsks.mockClear()

    await pass(3 * POLL_MS)
    expect(api.listOpenAsks).toHaveBeenCalledTimes(3)
    expect(second.result.current.asks).toBe(first.result.current.asks)

    first.unmount()
    await pass(0)
    api.listOpenAsks.mockClear()
    await pass(POLL_MS)
    expect(api.listOpenAsks).toHaveBeenCalledTimes(1)
  })

  it.each([
    ["the page is hidden", () => setPageVisibility("hidden"), () => setPageVisibility("visible")],
    ["the view is not shown", null, null],
  ])("does not read while %s, and reads at once when shown again", async (_name, hidePage, showPage) => {
    const reader = await mountReader()
    const hide = hidePage ?? (async () => { reader.rerender({ isShown: false }) })
    const show = showPage ?? (async () => { reader.rerender({ isShown: true }); await pass(0) })

    await hide()
    api.listOpenAsks.mockClear()
    await pass(100 * POLL_MS)
    expect(api.listOpenAsks).not.toHaveBeenCalled()

    await show()
    expect(api.listOpenAsks).toHaveBeenCalledTimes(1)
  })

  it("keeps the asks after a failed read", async () => {
    const reader = await mountReader()
    api.listOpenAsks.mockRejectedValue(new Error("backend down"))
    await pass(POLL_MS)
    expect(idsOf(reader)).toEqual(["a1"])
  })

  it("drops an answered ask from every reader, also from a read begun before the answer", async () => {
    const first = await mountReader()
    const second = await mountReader()
    let finishRead = (_asks: Ask[]) => {}
    api.listOpenAsks.mockReturnValueOnce(new Promise((resolve) => { finishRead = resolve }))
    await pass(POLL_MS)

    act(() => first.result.current.markAnswered("a1"))
    expect(idsOf(second)).toEqual([])
    await act(async () => finishRead([ask("a1")]))
    await pass(POLL_MS)
    expect(idsOf(first)).toEqual([])
    expect(idsOf(second)).toEqual([])
  })
})
