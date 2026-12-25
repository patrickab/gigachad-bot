// The reconnecting stream core on a transport driven by hand: resume, resync, backoff and connection states.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { clientPlatform, configureClient, type ClientPlatform } from "../../setup"
import type { StreamDefinition, StreamLink } from "../connection"

const BACKOFF = { initialMs: 100, maxMs: 400 }

interface Attempt {
  cursor: number | null
  link: StreamLink<string, number>
  isClosed: boolean
}

/** A transport whose connections the test drives by hand. */
function fakeTransport() {
  const attempts: Attempt[] = []
  const definition: StreamDefinition<string, number> = {
    connect(cursor, link) {
      const attempt: Attempt = { cursor, link, isClosed: false }
      attempts.push(attempt)
      return { close: () => { attempt.isClosed = true } }
    },
    isAfter: (cursor, previous) => cursor > previous,
    backoff: BACKOFF,
  }
  return { attempts, definition, latest: () => attempts[attempts.length - 1] }
}

const networkListeners = { online: new Set<() => void>(), offline: new Set<() => void>(), foreground: new Set<() => void>() }
let configuredPlatform: ClientPlatform

async function load() {
  vi.resetModules()
  return import("../connection")
}

beforeEach(() => {
  vi.useFakeTimers()
  configuredPlatform = clientPlatform()
  configureClient({
    ...configuredPlatform,
    onOnline(listener) {
      networkListeners.online.add(listener)
      return () => networkListeners.online.delete(listener)
    },
    onForeground(listener) {
      networkListeners.foreground.add(listener)
      return () => networkListeners.foreground.delete(listener)
    },
    onOffline(listener) {
      networkListeners.offline.add(listener)
      return () => networkListeners.offline.delete(listener)
    },
  })
})

afterEach(() => {
  configureClient(configuredPlatform)
  networkListeners.online.clear()
  networkListeners.offline.clear()
  networkListeners.foreground.clear()
  vi.useRealTimers()
})

describe("reconnecting stream core", () => {
  it("resumes from the last delivered cursor after a drop, without repeating or losing frames", async () => {
    const { createReconnectingStream } = await load()
    const transport = fakeTransport()
    const received: string[] = []
    createReconnectingStream(transport.definition).subscribe({ onFrame: (frame) => received.push(frame) })

    const first = transport.latest()
    expect(first.cursor).toBeNull()
    first.link.opened()
    first.link.deliver("a", 1)
    first.link.deliver("b", 2)
    first.link.dropped()
    expect(first.isClosed).toBe(true)
    first.link.deliver("late", 3)

    vi.advanceTimersByTime(BACKOFF.initialMs)
    const second = transport.latest()
    expect(second.cursor).toBe(2)
    second.link.opened()
    second.link.deliver("b", 2)
    second.link.deliver("c", 3)
    expect(received).toEqual(["a", "b", "c"])
  })

  it("signals one resync when a reopened stream cannot resume, and only then", async () => {
    const { createReconnectingStream } = await load()
    const transport = fakeTransport()
    let resyncs = 0
    const stream = createReconnectingStream(transport.definition)
    stream.subscribe({ onFrame: () => {}, onResync: () => { resyncs += 1 } })

    transport.latest().link.opened()
    transport.latest().link.dropped()
    vi.advanceTimersByTime(BACKOFF.initialMs)
    transport.latest().link.opened()
    expect(resyncs).toBe(1)

    transport.latest().link.deliver("a", 5)
    transport.latest().link.dropped()
    vi.advanceTimersByTime(BACKOFF.initialMs)
    transport.latest().link.opened()
    expect(resyncs).toBe(1)

    transport.latest().link.resync()
    expect(resyncs).toBe(2)
    expect(stream.cursor()).toBeNull()
  })

  it("closes the connection on the last unsubscribe and reconnects no more", async () => {
    const { createReconnectingStream } = await load()
    const transport = fakeTransport()
    const stream = createReconnectingStream(transport.definition)
    const unsubscribeFirst = stream.subscribe({ onFrame: () => {} })
    const unsubscribeSecond = stream.subscribe({ onFrame: () => {} })
    expect(transport.attempts).toHaveLength(1)

    unsubscribeFirst()
    expect(transport.latest().isClosed).toBe(false)
    unsubscribeSecond()
    expect(transport.latest().isClosed).toBe(true)

    transport.latest().link.dropped()
    vi.advanceTimersByTime(BACKOFF.maxMs * 10)
    expect(transport.attempts).toHaveLength(1)
  })

  it("reconnects at once when the page comes back to the foreground, and only a dropped stream", async () => {
    const { createReconnectingStream } = await load()
    const transport = fakeTransport()
    createReconnectingStream(transport.definition).subscribe({ onFrame: () => {} })
    const returnToForeground = () => networkListeners.foreground.forEach((listener) => listener())
    transport.latest().link.opened()
    returnToForeground()
    expect(transport.attempts).toHaveLength(1)

    transport.latest().link.dropped()
    returnToForeground()
    expect(transport.attempts).toHaveLength(2)

    transport.latest().link.opened()
    vi.advanceTimersByTime(BACKOFF.maxMs)
    expect(transport.attempts).toHaveLength(2)
  })

  it("moves through connecting, open, reconnecting and offline, per stream and in the aggregate", async () => {
    const { createReconnectingStream, connectionState, subscribeConnectionState, MAX_FAILED_ATTEMPTS } = await load()
    const feed = fakeTransport()
    const notices = fakeTransport()
    const feedStream = createReconnectingStream(feed.definition)
    const noticeStream = createReconnectingStream(notices.definition)
    const aggregates: string[] = []
    subscribeConnectionState((state) => aggregates.push(state))
    const feedStates: string[] = []
    feedStream.subscribeState((state) => feedStates.push(state))
    const stopFeed = feedStream.subscribe({ onFrame: () => {} })
    const stopNotices = noticeStream.subscribe({ onFrame: () => {} })

    expect([feedStream.state(), connectionState()]).toEqual(["connecting", "connecting"])
    feed.latest().link.opened()
    expect([feedStream.state(), connectionState()]).toEqual(["open", "connecting"])
    notices.latest().link.opened()
    expect(connectionState()).toBe("open")

    feed.latest().link.dropped()
    expect([feedStream.state(), noticeStream.state(), connectionState()]).toEqual(["reconnecting", "open", "reconnecting"])
    for (let attempt = 1; attempt < MAX_FAILED_ATTEMPTS; attempt += 1) {
      vi.advanceTimersByTime(BACKOFF.maxMs)
      feed.latest().link.dropped()
    }
    expect([feedStream.state(), connectionState()]).toEqual(["offline", "offline"])
    vi.advanceTimersByTime(BACKOFF.maxMs)
    feed.latest().link.opened()
    expect(connectionState()).toBe("open")

    for (const listener of networkListeners.offline) listener()
    expect([feedStream.state(), noticeStream.state()]).toEqual(["offline", "offline"])
    for (const listener of networkListeners.online) listener()
    expect(connectionState()).toBe("open")

    feed.latest().link.dropped()
    stopFeed()
    expect([feedStream.state(), connectionState()]).toEqual(["connecting", "open"])
    stopNotices()
    expect(feedStates).toEqual(["open", "reconnecting", "offline", "open", "offline", "open", "reconnecting", "connecting"])
    expect(aggregates).toEqual(["connecting", "open", "reconnecting", "offline", "open", "offline", "open", "reconnecting", "open"])
  })
})
