// The change feed's cursor: where a fresh page starts and where a dropped stream resumes.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

class FakeEventSource {
  static instances: FakeEventSource[] = []
  readonly handlers = new Map<string, (message: MessageEvent<string>) => void>()
  onerror: (() => void) | null = null
  closed = false

  constructor(readonly url: string, readonly options: EventSourceInit = {}) {
    FakeEventSource.instances.push(this)
  }

  addEventListener(name: string, handler: (message: MessageEvent<string>) => void): void {
    this.handlers.set(name, handler)
  }

  emit(name: string, data: unknown): void {
    this.handlers.get(name)?.({ type: name, data: JSON.stringify(data) } as MessageEvent<string>)
  }

  close(): void {
    this.closed = true
  }
}

const change = (seq: number, resource_key = "notes/a.md") =>
  ({ seq, resource_kind: "document", resource_key, version: 1, device_id: "other-device" })

/** The feed as a newly loaded page has it, with that page's device id. */
async function load() {
  vi.resetModules()
  const { getDeviceId } = await import("../../http/deviceId")
  return { ...await import("../changes"), getDeviceId }
}

const settled = async (promise: Promise<void>) => {
  let done = false
  void promise.then(() => { done = true })
  await Promise.resolve()
  await Promise.resolve()
  return done
}

beforeEach(() => {
  FakeEventSource.instances = []
  vi.useFakeTimers()
  vi.stubGlobal("EventSource", FakeEventSource)
  // The platform's online and focus signals listen on both, the only DOM a stream needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("sync stream cursor", () => {
  it("starts a fresh page at the announced head and reconnects from the last applied change", async () => {
    const { subscribeToChanges, syncCursorReady } = await load()
    const ready = syncCursorReady()
    const received: number[] = []
    subscribeToChanges((event) => received.push(event.seq))

    const [first] = FakeEventSource.instances
    expect(FakeEventSource.instances).toHaveLength(1)
    expect(first.url).toMatch(/\/sync\/stream$/)
    expect(await settled(ready)).toBe(false)

    first.emit("cursor", { seq: 41 })
    expect(await settled(ready)).toBe(true)
    first.emit("change", change(42))
    expect(received).toEqual([42])

    first.onerror?.()
    vi.advanceTimersByTime(1000)
    expect(FakeEventSource.instances[1].url).toMatch(/\/sync\/stream\?since=42$/)
  })

  it("replays from the start after a first connection that never announced the head", async () => {
    const { subscribeToChanges, syncCursorReady } = await load()
    subscribeToChanges(() => {})
    const ready = syncCursorReady()

    FakeEventSource.instances[0].onerror?.()
    expect(await settled(ready)).toBe(true)
    vi.advanceTimersByTime(1000)
    expect(FakeEventSource.instances[1].url).toMatch(/\/sync\/stream\?since=0$/)
  })

  it("lets reads start at the first replayed change from a server that sends no head", async () => {
    const { subscribeToChanges, syncCursorReady } = await load()
    const received: number[] = []
    subscribeToChanges((event) => received.push(event.seq))
    const ready = syncCursorReady()

    FakeEventSource.instances[0].emit("change", change(3))
    expect(await settled(ready)).toBe(true)
    expect(received).toEqual([3])
    vi.advanceTimersByTime(5_000)
    expect(FakeEventSource.instances[0].closed).toBe(false)
  })

  it("stops waiting for a head that does not arrive in time", async () => {
    const { subscribeToChanges, syncCursorReady } = await load()
    subscribeToChanges(() => {})
    const ready = syncCursorReady()

    vi.advanceTimersByTime(5_000)
    expect(await settled(ready)).toBe(true)
    expect(FakeEventSource.instances[0].closed).toBe(true)
    vi.advanceTimersByTime(1000)
    expect(FakeEventSource.instances[1].url).toMatch(/\/sync\/stream\?since=0$/)
  })

  it("keeps a stream that owes the head open until it arrives, then closes it when unused", async () => {
    const { subscribeToChanges, syncCursorReady } = await load()
    const unsubscribe = subscribeToChanges(() => {})
    const ready = syncCursorReady()
    unsubscribe()

    const [stream] = FakeEventSource.instances
    expect(stream.closed).toBe(false)
    stream.emit("cursor", { seq: 7 })
    expect(await settled(ready)).toBe(true)
    expect(stream.closed).toBe(true)

    subscribeToChanges(() => {})
    expect(FakeEventSource.instances[1].url).toMatch(/\/sync\/stream\?since=7$/)
  })

  it("leaves the connection it shares with requests when it falls silent", async () => {
    const { subscribeToChanges } = await load()
    subscribeToChanges(() => {})
    const [silent] = FakeEventSource.instances
    silent.emit("cursor", { seq: 41 })
    silent.emit("ping", {})

    vi.advanceTimersByTime(46_000)
    const [, fresh] = FakeEventSource.instances
    expect(silent.closed).toBe(true)
    expect(fresh.url).toMatch(/\/sync\/stream\?since=41$/)
    expect(fresh.options.withCredentials).toBe(!silent.options.withCredentials)
  })

  it("delivers this device's changes only to a subscriber that asked for them", async () => {
    const { subscribeToChanges, getDeviceId } = await load()
    const plain: number[] = []
    const own: number[] = []
    subscribeToChanges((event) => plain.push(event.seq))
    subscribeToChanges((event) => own.push(event.seq), { ownDevice: true })

    const [stream] = FakeEventSource.instances
    stream.emit("cursor", { seq: 1 })
    stream.emit("change", { ...change(2), device_id: getDeviceId() })
    stream.emit("change", change(3))
    expect(plain).toEqual([3])
    expect(own).toEqual([2, 3])
  })

  it("delivers a change to every page of the browser but the one that made it", async () => {
    const received: string[] = []
    const writer = await load()
    writer.subscribeToChanges(() => received.push("writer"))
    const otherTab = await load()
    otherTab.subscribeToChanges(() => received.push("other tab"))

    for (const stream of FakeEventSource.instances) {
      stream.emit("cursor", { seq: 1 })
      stream.emit("change", { ...change(2), device_id: writer.getDeviceId() })
    }
    expect(received).toEqual(["other tab"])
  })
})
