import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { observeFactoryChanges } from "../factoryChanges"

vi.mock("../urls", () => ({ apiWsUrl: (path: string) => `ws://backend${path}` }))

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
const latestSocket = () => FakeSocket.instances.at(-1)!

beforeEach(() => {
  vi.useFakeTimers()
  FakeSocket.instances = []
  vi.stubGlobal("WebSocket", FakeSocket)
})

afterEach(() => {
  vi.runOnlyPendingTimers()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("observeFactoryChanges", () => {
  it("runs every listener on a factory_changed frame and on each (re)open, over one socket", () => {
    const first = vi.fn()
    const second = vi.fn()
    const stopFirst = observeFactoryChanges(first)
    const stopSecond = observeFactoryChanges(second)
    expect(FakeSocket.instances.map((socket) => socket.url)).toEqual(["ws://backend/factory/changes"])

    latestSocket().open()
    latestSocket().receive(JSON.stringify({ type: "factory_changed" }))
    latestSocket().receive(JSON.stringify({ type: "other" }))
    latestSocket().receive("not json")
    expect(first).toHaveBeenCalledTimes(2)
    expect(second).toHaveBeenCalledTimes(2)

    latestSocket().drop()
    vi.runOnlyPendingTimers()
    expect(FakeSocket.instances).toHaveLength(2)
    latestSocket().open()
    expect(first).toHaveBeenCalledTimes(3)

    stopFirst()
    stopSecond()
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
