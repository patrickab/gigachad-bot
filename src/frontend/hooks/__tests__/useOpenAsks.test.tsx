// Tests of the shared read of the open asks: how many reads its views cause over a fake thread socket, and what they keep
// showing.
import { act, cleanup, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { Ask } from "@/lib/domain/decisions"

const api = vi.hoisted(() => ({ listOpenAsks: vi.fn<() => Promise<Ask[]>>() }))
vi.mock("@/lib/client/api", () => ({ ...api, ApiError: class extends Error {} }))

import { useOpenAsks } from "@/hooks/useOpenAsks"

const MINUTES_MS = 5 * 60_000
const IDLE_CLOSE_MS = 2_000
const LONGEST_BACKOFF_MS = 3_000
const ask = (id: string): Ask => ({
  id, at: "2026-01-01T00:00:00Z", question: "Which store?", problem: "", implications: "",
  options: [], default: null, asker: { session: "s1" }, answer: null, delivery: null, deliveryError: null,
})

class FakeSocket {
  static instances: FakeSocket[] = []
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: (() => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send() {}
  close() {}
}

const currentSocket = () => FakeSocket.instances.at(-1)!
const pass = (milliseconds: number) => act(async () => { await vi.advanceTimersByTimeAsync(milliseconds) })

async function openSocket() {
  act(() => { currentSocket().onopen?.() })
  await pass(0)
}

async function announceChange() {
  act(() => { currentSocket().onmessage?.({ data: JSON.stringify({ type: "asks_changed" }) }) })
  await pass(0)
}

async function setPageVisibility(state: DocumentVisibilityState) {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(state)
  vi.spyOn(document, "hidden", "get").mockReturnValue(state === "hidden")
  act(() => { document.dispatchEvent(new Event("visibilitychange")) })
  await pass(0)
}

/** A view of the asks, on an open socket. */
async function mountReader() {
  const reader = renderHook((props: { isShown: boolean }) => useOpenAsks(props), { initialProps: { isShown: true } })
  await pass(0)
  await openSocket()
  return reader
}

const idsOf = (reader: Awaited<ReturnType<typeof mountReader>>) => reader.result.current.asks.map(({ id }) => id)

beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal("WebSocket", FakeSocket)
  FakeSocket.instances = []
  api.listOpenAsks.mockReset().mockResolvedValue([ask("a1")])
})

afterEach(async () => {
  cleanup()
  await pass(IDLE_CLOSE_MS)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe("useOpenAsks", () => {
  it("reads once per announced change for two views, and never without one", async () => {
    const first = await mountReader()
    const second = await mountReader()
    api.listOpenAsks.mockClear()

    await pass(MINUTES_MS)
    expect(api.listOpenAsks).not.toHaveBeenCalled()

    api.listOpenAsks.mockResolvedValue([ask("a1"), ask("a2")])
    await announceChange()
    expect(api.listOpenAsks).toHaveBeenCalledTimes(1)
    expect(idsOf(first)).toEqual(["a1", "a2"])
    expect(second.result.current.asks).toBe(first.result.current.asks)
  })

  it.each(["the page is hidden", "the view is not shown"])("does not read while %s, and reads at once when shown again", async (reason) => {
    const reader = await mountReader()
    const isPageHidden = reason === "the page is hidden"
    if (isPageHidden) await setPageVisibility("hidden")
    else reader.rerender({ isShown: false })
    api.listOpenAsks.mockClear()

    await announceChange()
    await pass(MINUTES_MS)
    expect(api.listOpenAsks).not.toHaveBeenCalled()

    if (isPageHidden) await setPageVisibility("visible")
    else reader.rerender({ isShown: true })
    await pass(0)
    expect(api.listOpenAsks).toHaveBeenCalledTimes(1)
  })

  it("reads once after the socket reopened", async () => {
    await mountReader()
    await mountReader()
    api.listOpenAsks.mockClear()

    act(() => { currentSocket().onclose?.() })
    await pass(LONGEST_BACKOFF_MS)
    expect(api.listOpenAsks).not.toHaveBeenCalled()

    await openSocket()
    expect(api.listOpenAsks).toHaveBeenCalledTimes(1)
  })

  it("keeps the asks after a failed read", async () => {
    const reader = await mountReader()
    api.listOpenAsks.mockRejectedValue(new Error("backend down"))
    await announceChange()
    expect(idsOf(reader)).toEqual(["a1"])
  })

  it("drops an answered ask from every reader, also from a read begun before the answer", async () => {
    const first = await mountReader()
    const second = await mountReader()
    let finishRead = (_asks: Ask[]) => {}
    api.listOpenAsks.mockReturnValueOnce(new Promise((resolve) => { finishRead = resolve }))
    await announceChange()

    act(() => first.result.current.markAnswered("a1"))
    expect(idsOf(second)).toEqual([])
    await act(async () => finishRead([ask("a1")]))
    await pass(0)
    expect(idsOf(first)).toEqual([])
    expect(idsOf(second)).toEqual([])
  })
})
