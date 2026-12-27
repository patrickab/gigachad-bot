// When a view's read runs: on showing, on notices of its topics over a fake socket, and on the slow repeat.
import { act, cleanup, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useFactoryNotices } from "@/hooks/useFactoryNotices"
import type { FactoryTopic } from "@/lib/client"

class FakeSocket {
  static instances: FakeSocket[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onclose: (() => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  close() {}
}

const REST_MS = 2_000
const MINUTES_MS = 5 * 60_000
const FALLBACK_MS = 45_000
const latestSocket = () => FakeSocket.instances.at(-1)!
const advance = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
const settle = () => advance(0)

async function notify(topics: FactoryTopic[] = ["task:1"]) {
  act(() => latestSocket().onmessage?.({ data: JSON.stringify({ type: "factory_changed", topics }) }))
  await settle()
}

async function setPageVisibility(state: DocumentVisibilityState) {
  vi.spyOn(document, "visibilityState", "get").mockReturnValue(state)
  act(() => { document.dispatchEvent(new Event("visibilitychange")) })
  await settle()
}

interface ReaderProps {
  read: () => Promise<unknown> | void
  topics?: FactoryTopic[]
  isShown?: boolean
  fallbackMs?: number | null
}

/** A mounted view that follows task 1, with its rest after the first read over. */
async function mountReader(props: Partial<ReaderProps> = {}) {
  const read = vi.fn(() => Promise.resolve())
  const initialProps: ReaderProps = { read, ...props }
  const { rerender, unmount } = renderHook(
    ({ read, topics = ["task:1"], ...options }: ReaderProps) => useFactoryNotices(read, { topics, ...options }),
    { initialProps },
  )
  act(() => latestSocket()?.onopen?.())
  await advance(REST_MS)
  return { read, unmount, update: (changed: Partial<ReaderProps>) => rerender({ ...initialProps, ...changed }) }
}

/** A read that stays under way until `finishNext`. */
function slowRead() {
  const finishers: (() => void)[] = []
  const read = vi.fn(() => new Promise<void>((resolve) => { finishers.push(resolve) }))
  return { read, finishNext: () => finishers.shift()!() }
}

beforeEach(() => {
  vi.useFakeTimers()
  FakeSocket.instances = []
  vi.stubGlobal("WebSocket", FakeSocket)
})

afterEach(() => {
  cleanup()
  // Closes the socket the module keeps for a remount
  vi.runOnlyPendingTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe("useFactoryNotices", () => {
  it("reads once on showing and not again over minutes without a notice", async () => {
    const { read } = await mountReader()
    await advance(MINUTES_MS)
    expect(read).toHaveBeenCalledTimes(1)
  })

  it("reads once per notice of its topics, not for others", async () => {
    const { read } = await mountReader()
    await notify(["task:2"])
    expect(read).toHaveBeenCalledTimes(1)
    await notify()
    expect(read).toHaveBeenCalledTimes(2)
    await advance(REST_MS)
    await notify()
    expect(read).toHaveBeenCalledTimes(3)
  })

  it("reads once after a reopened connection", async () => {
    const { read } = await mountReader()
    act(() => latestSocket().onclose?.())
    await advance(REST_MS)
    act(() => latestSocket().onopen?.())
    await advance(MINUTES_MS)
    expect(read).toHaveBeenCalledTimes(2)
  })

  it("rests between any read and the next one a notice causes", async () => {
    const { read } = await mountReader({ fallbackMs: FALLBACK_MS })
    await advance(FALLBACK_MS - REST_MS)
    expect(read).toHaveBeenCalledTimes(2)
    await notify()
    await advance(REST_MS - 1)
    expect(read).toHaveBeenCalledTimes(2)
    await advance(1)
    expect(read).toHaveBeenCalledTimes(3)
  })

  it("neither reads nor keeps a timer while the page is hidden, and reads once on showing again", async () => {
    const { read } = await mountReader({ fallbackMs: FALLBACK_MS })
    await notify()
    // Waits for its rest when the page hides
    await notify()
    await setPageVisibility("hidden")
    await notify()
    await advance(MINUTES_MS)
    expect(read).toHaveBeenCalledTimes(2)
    expect(vi.getTimerCount()).toBe(0)

    await setPageVisibility("visible")
    expect(read).toHaveBeenCalledTimes(3)
  })

  it("does not read while the view is not shown", async () => {
    const { read, update } = await mountReader({ isShown: false, fallbackMs: FALLBACK_MS })
    await advance(MINUTES_MS)
    expect(read).not.toHaveBeenCalled()
    update({ isShown: true })
    await settle()
    expect(read).toHaveBeenCalledTimes(1)
  })

  it("repeats only while an interval is given, and a changed interval reads nothing by itself", async () => {
    const { read, update } = await mountReader()
    update({ fallbackMs: FALLBACK_MS })
    await advance(FALLBACK_MS - 1)
    expect(read).toHaveBeenCalledTimes(1)
    await advance(1)
    expect(read).toHaveBeenCalledTimes(2)
    update({ fallbackMs: null })
    await advance(MINUTES_MS)
    expect(read).toHaveBeenCalledTimes(2)
  })

  it("never reads twice at a time: notices and repeats during a read cost one more after it", async () => {
    const { read, finishNext } = slowRead()
    await mountReader({ read, fallbackMs: FALLBACK_MS })
    await notify()
    await notify()
    await advance(FALLBACK_MS)
    expect(read).toHaveBeenCalledTimes(1)
    finishNext()
    await advance(REST_MS)
    expect(read).toHaveBeenCalledTimes(2)
  })

  it("waits on showing again for the read under way since before the view was hidden", async () => {
    const { read, finishNext } = slowRead()
    const { update } = await mountReader({ read })
    update({ isShown: false })
    update({ isShown: true })
    await settle()
    expect(read).toHaveBeenCalledTimes(1)
    finishNext()
    await advance(MINUTES_MS)
    expect(read).toHaveBeenCalledTimes(2)
  })

  it("reads nothing for an equal topic list, and once for other topics, which it follows from then on", async () => {
    const { read, update } = await mountReader()
    update({ topics: ["task:1"] })
    await settle()
    expect(read).toHaveBeenCalledTimes(1)
    update({ topics: ["task:2"] })
    await advance(REST_MS)
    expect(read).toHaveBeenCalledTimes(2)
    await notify(["task:1"])
    expect(read).toHaveBeenCalledTimes(2)
    await notify(["task:2"])
    expect(read).toHaveBeenCalledTimes(3)
  })

  it("calls the latest read", async () => {
    const { read, update } = await mountReader()
    const latestRead = vi.fn(() => Promise.resolve())
    update({ read: latestRead })
    await notify()
    expect(read).toHaveBeenCalledTimes(1)
    expect(latestRead).toHaveBeenCalledTimes(1)
  })
})
