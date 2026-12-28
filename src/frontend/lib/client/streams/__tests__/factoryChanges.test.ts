// The factory's change notices over a fake socket: one shared socket, and never two overlapping runs of a listener.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { connectionState } from "../connection"
import { observeFactoryChanges } from "../factoryChanges"

vi.mock("../../urls", () => ({ apiWsUrl: (path: string) => `ws://backend${path}` }))

class FakeSocket {
  static instances: FakeSocket[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onclose: (() => void) | null = null
  isClosedByClient = false

  constructor(readonly url: string) {
    FakeSocket.instances.push(this)
  }

  close() {
    this.isClosedByClient = true
  }

  open() { this.onopen?.() }

  /** The connection breaks under the client. */
  drop() { this.onclose?.() }

  receive(data: unknown) { this.onmessage?.({ data }) }
}

const IDLE_CLOSE_MS = 2_000
const REST_MS = 2_000
const latestSocket = () => FakeSocket.instances.at(-1)!

beforeEach(() => {
  vi.useFakeTimers()
  FakeSocket.instances = []
  vi.stubGlobal("WebSocket", FakeSocket)
  // The platform's online and focus signals listen on both, the only DOM a stream needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
})

afterEach(() => {
  vi.runOnlyPendingTimers()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("observeFactoryChanges", () => {
  it("runs every listener on a factory_changed frame, over one socket", () => {
    const first = vi.fn()
    const second = vi.fn()
    const stopFirst = observeFactoryChanges(first)
    const stopSecond = observeFactoryChanges(second)
    expect(FakeSocket.instances.map((socket) => socket.url)).toEqual(["ws://backend/factory/changes"])

    latestSocket().open()
    latestSocket().receive(JSON.stringify({ type: "factory_changed" }))
    latestSocket().receive(JSON.stringify({ type: "other" }))
    expect(first).toHaveBeenCalledTimes(1)
    expect(second).toHaveBeenCalledTimes(1)

    stopFirst()
    stopSecond()
  })

  it("reports a frame that is no JSON on the console and hears the next one on the same connection", () => {
    const reported = vi.spyOn(console, "error").mockImplementation(() => {})
    const listener = vi.fn()
    const stop = observeFactoryChanges(listener)
    latestSocket().open()

    latestSocket().receive("not json")
    expect(reported).toHaveBeenCalledTimes(1)
    expect(listener).not.toHaveBeenCalled()
    expect(connectionState()).toBe("open")

    latestSocket().receive(JSON.stringify({ type: "factory_changed" }))
    expect(listener).toHaveBeenCalledTimes(1)
    expect(FakeSocket.instances).toHaveLength(1)
    expect(latestSocket().isClosedByClient).toBe(false)
    stop()
    reported.mockRestore()
  })

  it("never overlaps a listener's runs: notices meanwhile become one more run after its rest", async () => {
    const finish: (() => void)[] = []
    const listener = vi.fn(() => new Promise<void>((resolve) => { finish.push(resolve) }))
    const notice = () => latestSocket().receive(JSON.stringify({ type: "factory_changed" }))
    const stop = observeFactoryChanges(listener)
    latestSocket().open()

    notice()
    notice()
    await vi.advanceTimersByTimeAsync(60_000)
    notice()
    expect(listener).toHaveBeenCalledTimes(1)

    finish[0]()
    await vi.advanceTimersByTimeAsync(REST_MS - 1)
    expect(listener).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(1)
    expect(listener).toHaveBeenCalledTimes(2)

    finish[1]()
    await vi.advanceTimersByTimeAsync(60_000)
    expect(listener).toHaveBeenCalledTimes(2)
    stop()
  })

  it("drops the run that waits when the listener leaves", async () => {
    const listener = vi.fn(() => Promise.resolve())
    const notice = () => latestSocket().receive(JSON.stringify({ type: "factory_changed" }))
    const stop = observeFactoryChanges(listener)
    latestSocket().open()
    notice()
    await vi.advanceTimersByTimeAsync(0)
    notice()
    stop()
    await vi.advanceTimersByTimeAsync(60_000)
    expect(listener).toHaveBeenCalledTimes(1)
  })

  it("runs every listener once as a resync on a reopen after a drop, not on the first open", () => {
    const listener = vi.fn()
    const stop = observeFactoryChanges(listener)
    expect(connectionState()).toBe("connecting")
    latestSocket().open()
    expect(listener).not.toHaveBeenCalled()
    expect(connectionState()).toBe("open")

    latestSocket().drop()
    expect(connectionState()).toBe("reconnecting")
    vi.runOnlyPendingTimers()
    expect(FakeSocket.instances).toHaveLength(2)
    latestSocket().open()
    expect(listener).toHaveBeenCalledTimes(1)
    expect(connectionState()).toBe("open")

    stop()
  })

  it.each([
    { frame: "holding a followed topic", topics: ["other", "task:1"], isHeard: true },
    { frame: "of other topics", topics: ["task:2", "release"], isHeard: false },
    { frame: "with an empty topic list", topics: [], isHeard: false },
    { frame: "without topics", topics: undefined, isHeard: true },
    { frame: "whose topics are no list", topics: "task:2", isHeard: true },
    { frame: "whose topics are not all strings", topics: ["task:2", 7], isHeard: true },
  ])("runs a listener with topics by them on a frame $frame, one without topics always", ({ topics, isHeard }) => {
    const withTopics = vi.fn()
    const withoutTopics = vi.fn()
    const stops = [observeFactoryChanges(withTopics, ["task:1", "decisions"]), observeFactoryChanges(withoutTopics)]
    latestSocket().open()

    latestSocket().receive(JSON.stringify({ type: "factory_changed", topics }))
    expect(withTopics).toHaveBeenCalledTimes(isHeard ? 1 : 0)
    expect(withoutTopics).toHaveBeenCalledTimes(1)
    stops.forEach((stop) => stop())
  })

  it("runs a listener with topics on the resync after a drop", () => {
    const listener = vi.fn()
    const stop = observeFactoryChanges(listener, ["task:1"])
    latestSocket().open()
    latestSocket().drop()
    vi.runOnlyPendingTimers()
    latestSocket().open()
    expect(listener).toHaveBeenCalledTimes(1)
    stop()
  })

  it("closes the socket a while after the last listener left, and keeps it for one that comes back meanwhile", () => {
    const stop = observeFactoryChanges(() => {})
    const socket = latestSocket()
    stop()
    const stopAgain = observeFactoryChanges(() => {})
    vi.advanceTimersByTime(IDLE_CLOSE_MS)
    expect(socket.isClosedByClient).toBe(false)
    expect(FakeSocket.instances).toHaveLength(1)

    stopAgain()
    vi.advanceTimersByTime(IDLE_CLOSE_MS)
    expect(socket.isClosedByClient).toBe(true)
  })
})
