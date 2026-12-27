// The thread socket's per-thread resume against a fake socket: cursors survive a drop, the server's `resync` reloads one
// thread, an `error` frame resubscribes the thread from its cursor after the backoff, except for a 404. A thread is read
// on the backend's `subscribed` answer, which the fake sends at once unless a test holds it back.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { EngineEvent, ThreadId } from "@/lib/domain/threads"
import type { ConnectionState } from "../connection"
import { observeThreadSocket, subscribeThread, type ThreadSubscriber } from "../threadSocket"

vi.mock("../../urls", () => ({ threadsSocketUrl: () => "ws://backend/threads/ws" }))

const IDLE_CLOSE_MS = 2_000
const LONGEST_BACKOFF_MS = 3_000
const at = "2026-01-01T00:00:00Z"

class FakeSocket {
  static instances: FakeSocket[] = []
  static isHoldingSubscribed = false
  sent: { type: string; threadId: string; cursor?: string }[] = []
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: (() => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send(data: string) {
    const frame = JSON.parse(data)
    this.sent.push(frame)
    const isAnswered = frame.type === "subscribe" && !FakeSocket.isHoldingSubscribed
    if (isAnswered) this.emit({ type: "subscribed", threadId: frame.threadId, resumed: frame.cursor !== undefined })
  }

  close() {}

  open() { this.onopen?.() }

  emit(frame: object) { this.onmessage?.({ data: JSON.stringify(frame) }) }

  /** The connection breaks under the client. */
  drop() { this.onclose?.() }

  subscribes(threadId: ThreadId) {
    return this.sent.filter((frame) => frame.type === "subscribe" && frame.threadId === threadId)
  }
}

function eventFrame(threadId: ThreadId, cursor: string): object {
  const event: EngineEvent = {
    type: "item.added", item: { id: cursor, turn: "turn-1", at, type: "assistant", text: cursor }, cursor, session: threadId, at,
  }
  return { type: "event", threadId, event }
}

/** What one thread's subscriber heard, in order. */
interface Heard {
  events: string[]
  reloads: number
  errors: number[]
  summaryChanges: number
  uiPartsChanges: number
  toolStatusChanges: number
  connection: ConnectionState[]
}

const releases: (() => void)[] = []

function watch(threadId: ThreadId): Heard {
  const heard: Heard = { events: [], reloads: 0, errors: [], summaryChanges: 0, uiPartsChanges: 0, toolStatusChanges: 0, connection: [] }
  const subscriber: ThreadSubscriber = {
    onEvent: (event) => heard.events.push(event.cursor),
    onReload: () => { heard.reloads += 1 },
    onSummaryChanged: () => { heard.summaryChanges += 1 },
    onUiPartsChanged: () => { heard.uiPartsChanges += 1 },
    onToolStatusChanged: () => { heard.toolStatusChanges += 1 },
    onError: (status) => heard.errors.push(status),
    onConnection: (state) => heard.connection.push(state),
  }
  releases.push(subscribeThread(threadId, subscriber))
  return heard
}

function currentSocket(): FakeSocket {
  return FakeSocket.instances.at(-1)!
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal("WebSocket", FakeSocket)
  // The platform's online and focus signals listen on both, the only DOM a stream needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
  FakeSocket.instances = []
  FakeSocket.isHoldingSubscribed = false
})

afterEach(() => {
  releases.splice(0).forEach((release) => release())
  vi.advanceTimersByTime(IDLE_CLOSE_MS)
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("the thread socket", () => {
  it("resumes each thread from its last cursor after a drop, with no event repeated or lost", () => {
    const a = watch("a")
    const b = watch("b")
    const first = currentSocket()
    first.open()
    first.emit(eventFrame("a", "a1"))
    first.emit(eventFrame("b", "b1"))
    first.emit(eventFrame("a", "a2"))
    first.drop()
    first.emit(eventFrame("a", "late"))
    expect(a.connection.at(-1)).toBe("reconnecting")

    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)
    const second = currentSocket()
    expect(second).not.toBe(first)
    second.open()
    second.emit(eventFrame("a", "a3"))

    expect(second.subscribes("a")).toEqual([{ type: "subscribe", threadId: "a", cursor: "a2" }])
    expect(second.subscribes("b")).toEqual([{ type: "subscribe", threadId: "b", cursor: "b1" }])
    expect(a.events).toEqual(["a1", "a2", "a3"])
    expect(b.events).toEqual(["b1"])
    expect([a.reloads, b.reloads]).toEqual([1, 1])
    expect(a.connection.at(-1)).toBe("open")
  })

  it("reads a thread only once its subscription stands: by a reload without a cursor, else its parts", () => {
    FakeSocket.isHoldingSubscribed = true
    const thread = watch("w")
    const socket = currentSocket()
    socket.open()
    const readsHeard = () => [thread.reloads, thread.summaryChanges, thread.uiPartsChanges, thread.toolStatusChanges]
    expect(readsHeard()).toEqual([0, 0, 0, 0])

    socket.emit({ type: "subscribed", threadId: "w", resumed: false })
    expect(readsHeard()).toEqual([1, 0, 0, 0])

    socket.emit({ type: "subscribed", threadId: "w", resumed: true })
    expect(readsHeard()).toEqual([1, 1, 1, 1])
  })

  it("does not resume a never-read thread from the cursor of an event that arrived before its first reload", () => {
    FakeSocket.isHoldingSubscribed = true
    watch("l")
    const first = currentSocket()
    first.open()
    first.emit(eventFrame("l", "l1"))

    first.drop()
    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)
    currentSocket().open()

    expect(currentSocket().subscribes("l")).toEqual([{ type: "subscribe", threadId: "l" }])
  })

  it("tells the subscriber to read UI parts and status lines again on a resubscription with a cursor", () => {
    const slept = watch("s")
    const first = currentSocket()
    first.open()
    first.emit(eventFrame("s", "s1"))
    expect([slept.uiPartsChanges, slept.toolStatusChanges]).toEqual([0, 0])

    first.drop()
    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)
    currentSocket().open()
    expect([slept.uiPartsChanges, slept.toolStatusChanges]).toEqual([1, 1])

    currentSocket().emit({ type: "error", threadId: "s", status: 503, message: "engine down" })
    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)
    expect([slept.uiPartsChanges, slept.toolStatusChanges]).toEqual([2, 2])
  })

  it("reloads only the resynced thread, once, and subscribes it without a cursor", () => {
    const resynced = watch("r")
    const other = watch("o")
    const socket = currentSocket()
    socket.open()
    socket.emit(eventFrame("r", "r1"))
    socket.emit(eventFrame("o", "o1"))

    socket.emit({ type: "resync", threadId: "r" })

    expect(socket.subscribes("r").at(-1)).toEqual({ type: "subscribe", threadId: "r" })
    expect([resynced.reloads, other.reloads]).toEqual([2, 1])
    expect(socket.subscribes("o")).toHaveLength(1)
  })

  it("resubscribes a thread from its cursor after an error frame, reconnecting meanwhile", () => {
    const failed = watch("e")
    const socket = currentSocket()
    socket.open()
    socket.emit(eventFrame("e", "e1"))

    socket.emit({ type: "error", threadId: "e", status: 503, message: "engine down" })
    expect(failed.errors).toEqual([503])
    expect(failed.connection.at(-1)).toBe("reconnecting")
    expect(socket.subscribes("e")).toHaveLength(1)

    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)
    socket.emit(eventFrame("e", "e2"))

    expect(socket.subscribes("e").at(-1)).toEqual({ type: "subscribe", threadId: "e", cursor: "e1" })
    expect(failed.events).toEqual(["e1", "e2"])
    expect(failed.reloads).toBe(1)
    expect(failed.connection.at(-1)).toBe("open")
  })

  it("tells observers, and no thread subscriber, of changed asks and decided entries", () => {
    const thread = watch("d")
    const heard: string[] = []
    releases.push(observeThreadSocket({
      onAsksChanged: () => heard.push("asks"),
      onDecidedChanged: () => heard.push("decided"),
    }))
    const socket = currentSocket()
    socket.open()
    const threadHeard = structuredClone(thread)

    socket.emit({ type: "asks_changed" })
    socket.emit({ type: "decided_changed" })

    expect(heard).toEqual(["asks", "decided"])
    expect(thread).toEqual(threadHeard)
  })

  it("does not retry a thread the server answered with 404", () => {
    const missing = watch("m")
    const socket = currentSocket()
    socket.open()

    socket.emit({ type: "error", threadId: "m", status: 404, message: "unknown thread" })
    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)

    expect(missing.errors).toEqual([404])
    expect(socket.subscribes("m")).toHaveLength(1)
    expect(missing.connection.at(-1)).toBe("open")
  })
})
