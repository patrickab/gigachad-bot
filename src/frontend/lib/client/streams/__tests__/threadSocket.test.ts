// The thread socket over a fake one, which answers `subscribed` at once unless a test holds it back.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { FakeSocket, latestSocket, stubFakeSocket } from "@/__tests__/fakeSocket"
import type { EngineEvent, ThreadId } from "@/lib/domain/threads"
import type { ConnectionState } from "../connection"
import { observeThreadSocket, subscribeThread, type ThreadSubscriber } from "../threadSocket"

vi.mock("../../urls", () => ({ threadsSocketUrl: () => "ws://backend/threads/ws" }))

const IDLE_CLOSE_MS = 2_000
const LONGEST_BACKOFF_MS = 3_000
const at = "2026-01-01T00:00:00Z"

interface SentFrame {
  type: string
  threadId: ThreadId
  cursor?: string
}

/** Answers each `subscribe` with `subscribed`, unless a test holds that back. */
class AnsweringSocket extends FakeSocket {
  static isHoldingSubscribed = false

  send(data: string): void {
    super.send(data)
    const frame: SentFrame = JSON.parse(data)
    const isAnswered = frame.type === "subscribe" && !AnsweringSocket.isHoldingSubscribed
    if (isAnswered) this.receive({ type: "subscribed", threadId: frame.threadId, resumed: frame.cursor !== undefined })
  }

  subscribes(threadId: ThreadId): SentFrame[] {
    const frames = this.frames as SentFrame[]
    return frames.filter((frame) => frame.type === "subscribe" && frame.threadId === threadId)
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

function currentSocket(): AnsweringSocket {
  return latestSocket() as AnsweringSocket
}

beforeEach(() => {
  vi.useFakeTimers()
  stubFakeSocket()
  vi.stubGlobal("WebSocket", AnsweringSocket)
  // The platform's online and focus signals listen on both, the only DOM a stream needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
  AnsweringSocket.isHoldingSubscribed = false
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
    first.receive(eventFrame("a", "a1"))
    first.receive(eventFrame("b", "b1"))
    first.receive(eventFrame("a", "a2"))
    first.drop()
    first.receive(eventFrame("a", "late"))
    expect(a.connection.at(-1)).toBe("reconnecting")

    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)
    const second = currentSocket()
    expect(second).not.toBe(first)
    second.open()
    second.receive(eventFrame("a", "a3"))

    expect(second.subscribes("a")).toEqual([{ type: "subscribe", threadId: "a", cursor: "a2" }])
    expect(second.subscribes("b")).toEqual([{ type: "subscribe", threadId: "b", cursor: "b1" }])
    expect(a.events).toEqual(["a1", "a2", "a3"])
    expect(b.events).toEqual(["b1"])
    expect([a.reloads, b.reloads]).toEqual([1, 1])
    expect(a.connection.at(-1)).toBe("open")
  })

  it("reads a thread only once its subscription stands: by a reload without a cursor, else its parts", () => {
    AnsweringSocket.isHoldingSubscribed = true
    const thread = watch("w")
    const socket = currentSocket()
    socket.open()
    const readsHeard = () => [thread.reloads, thread.summaryChanges, thread.uiPartsChanges, thread.toolStatusChanges]
    expect(readsHeard()).toEqual([0, 0, 0, 0])

    socket.receive({ type: "subscribed", threadId: "w", resumed: false })
    expect(readsHeard()).toEqual([1, 0, 0, 0])

    socket.receive({ type: "subscribed", threadId: "w", resumed: true })
    expect(readsHeard()).toEqual([1, 1, 1, 1])
  })

  it("does not resume a never-read thread from the cursor of an event that arrived before its first reload", () => {
    AnsweringSocket.isHoldingSubscribed = true
    watch("l")
    const first = currentSocket()
    first.open()
    first.receive(eventFrame("l", "l1"))

    first.drop()
    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)
    currentSocket().open()

    expect(currentSocket().subscribes("l")).toEqual([{ type: "subscribe", threadId: "l" }])
  })

  it("tells the subscriber to read UI parts and status lines again on a resubscription with a cursor", () => {
    const slept = watch("s")
    const first = currentSocket()
    first.open()
    first.receive(eventFrame("s", "s1"))
    expect([slept.uiPartsChanges, slept.toolStatusChanges]).toEqual([0, 0])

    first.drop()
    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)
    currentSocket().open()
    expect([slept.uiPartsChanges, slept.toolStatusChanges]).toEqual([1, 1])

    currentSocket().receive({ type: "error", threadId: "s", status: 503, message: "engine down" })
    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)
    expect([slept.uiPartsChanges, slept.toolStatusChanges]).toEqual([2, 2])
  })

  it("reloads only the resynced thread, once, and subscribes it without a cursor", () => {
    const resynced = watch("r")
    const other = watch("o")
    const socket = currentSocket()
    socket.open()
    socket.receive(eventFrame("r", "r1"))
    socket.receive(eventFrame("o", "o1"))

    socket.receive({ type: "resync", threadId: "r" })

    expect(socket.subscribes("r").at(-1)).toEqual({ type: "subscribe", threadId: "r" })
    expect([resynced.reloads, other.reloads]).toEqual([2, 1])
    expect(socket.subscribes("o")).toHaveLength(1)
  })

  it("resubscribes a thread from its cursor after an error frame, reconnecting meanwhile", () => {
    const failed = watch("e")
    const socket = currentSocket()
    socket.open()
    socket.receive(eventFrame("e", "e1"))

    socket.receive({ type: "error", threadId: "e", status: 503, message: "engine down" })
    expect(failed.errors).toEqual([503])
    expect(failed.connection.at(-1)).toBe("reconnecting")
    expect(socket.subscribes("e")).toHaveLength(1)

    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)
    socket.receive(eventFrame("e", "e2"))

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

    socket.receive({ type: "asks_changed" })
    socket.receive({ type: "decided_changed" })

    expect(heard).toEqual(["asks", "decided"])
    expect(thread).toEqual(threadHeard)
  })

  it("does not retry a thread the server answered with 404", () => {
    const missing = watch("m")
    const socket = currentSocket()
    socket.open()

    socket.receive({ type: "error", threadId: "m", status: 404, message: "unknown thread" })
    vi.advanceTimersByTime(LONGEST_BACKOFF_MS)

    expect(missing.errors).toEqual([404])
    expect(socket.subscribes("m")).toHaveLength(1)
    expect(missing.connection.at(-1)).toBe("open")
  })
})
