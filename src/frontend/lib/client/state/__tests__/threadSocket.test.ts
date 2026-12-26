// The shared thread socket against a fake backend: resubscribe with the last cursor after a reconnect, re-read on resync,
// retry of a failed reload.
// @vitest-environment node
import { act } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { EngineEvent, ThreadSummary, TranscriptItem } from "@/lib/domain/threads"
import { liveThread, seedThreadSummary } from "../liveThread"

/** The backend's end of the page's socket: the real `threadSocket` talks to it. */
class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  readyState = 0
  sent: { type: string; threadId: string; cursor?: string }[] = []
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: ((event: { reason: string }) => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send(data: string) {
    const frame = JSON.parse(data)
    this.sent.push(frame)
    if (frame.type === "subscribe") this.emit({ type: "subscribed", threadId: frame.threadId, resumed: frame.cursor !== undefined })
  }

  close() {}

  open() {
    this.readyState = FakeSocket.OPEN
    act(() => this.onopen?.())
  }

  emit(frame: object) {
    act(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }

  drop() {
    this.readyState = 3
    act(() => this.onclose?.({ reason: "gone" }))
  }
}

const at = "2026-01-01T00:00:00Z"

function assistant(id: string): TranscriptItem {
  return { id, turn: "turn-1", at, type: "assistant", text: id }
}

function added(threadId: string, id: string, cursor: string): object {
  const event: EngineEvent = { type: "item.added", item: assistant(id), cursor, session: threadId, at }
  return { type: "event", threadId, event }
}

function summary(threadId: string): ThreadSummary {
  return {
    threadId, title: null, cwd: "/repo", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: at, updatedAt: at, status: "idle", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null,
  }
}

/** The backend's persisted items per thread, and the item reads not answered yet. */
const persisted = new Map<string, TranscriptItem[]>()
/** The query of each read of a paged transcript. */
const pageReads: string[] = []
/** The items of threads answered page by page, oldest page first. */
const pagedItems = new Map<string, TranscriptItem[][]>()
const heldItemReads: (() => void)[] = []
let holdItemReads = false
const itemReads: string[] = []
/** The statuses the next item reads fail with, one each. */
const itemReadFailures: number[] = []

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const path = new URL(String(input)).pathname
  const [, threadId, rest] = path.match(/\/threads\/([^/]+)(\/items|\/checkpoints|\/pending|\/tool-status|\/ui-parts)?$/) ?? []
  if (!threadId) throw new Error(`Unexpected request ${path}`)
  if (!rest) return jsonResponse(summary(threadId))
  if (rest === "/checkpoints") return jsonResponse([])
  if (rest === "/pending") return jsonResponse([])
  if (rest === "/tool-status") return jsonResponse({ lines: [] })
  if (rest === "/ui-parts") return jsonResponse({ parts: [] })
  itemReads.push(threadId)
  const failure = itemReadFailures.shift()
  if (failure) return new Response("down", { status: failure })
  if (holdItemReads) await new Promise<void>((resolve) => heldItemReads.push(resolve))
  init?.signal?.throwIfAborted()
  const pages = pagedItems.get(threadId)
  if (pages) {
    const { searchParams } = new URL(String(input))
    pageReads.push(searchParams.toString())
    const pageOf = (id: string | null) => pages.findIndex((page) => page[0].id === id)
    const [before, since] = [searchParams.get("before"), searchParams.get("since")]
    const end = before === null ? pages.length : pageOf(before)
    const start = searchParams.get("whole") === "true" ? 0 : since === null ? end - 1 : pageOf(since)
    const earlier = start > 0 ? { before: pages[start][0].id, toolNames: ["browser"] } : null
    return jsonResponse({ items: pages.slice(start, end).flat(), earlier })
  }
  return jsonResponse({ items: persisted.get(threadId) ?? [] })
}

function currentSocket(): FakeSocket {
  return FakeSocket.instances.at(-1)!
}

function subscribes(socket: FakeSocket, threadId: string) {
  return socket.sent.filter((frame) => frame.type === "subscribe" && frame.threadId === threadId)
}

function itemIds(threadId: string): string[] {
  const { transcript } = liveThread(threadId).store.get().thread
  return [...transcript.items, ...(transcript.streaming ? [transcript.streaming] : [])].map((item) => item.itemId)
}

async function waitForItems(threadId: string, expected: string[]) {
  await vi.waitFor(() => expect(itemIds(threadId)).toEqual(expected))
}

const releases: (() => void)[] = []

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  // The platform's online and focus signals listen on both, the only DOM a live thread needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

afterEach(() => {
  releases.splice(0).forEach((release) => release())
  persisted.clear()
  itemReads.length = 0
  itemReadFailures.length = 0
  vi.useRealTimers()
  holdItemReads = false
})

describe("the thread socket", () => {
  it("resubscribes each thread with its last cursor after a reconnect, without re-reading items", async () => {
    persisted.set("a", [assistant("a0")])
    persisted.set("b", [assistant("b0")])
    releases.push(liveThread("a").attach(), liveThread("b").attach())
    const first = currentSocket()
    first.open()
    expect(subscribes(first, "a")).toEqual([{ type: "subscribe", threadId: "a" }])
    await waitForItems("a", ["a0"])
    await waitForItems("b", ["b0"])

    first.emit(added("a", "a1", "ca1"))
    first.emit(added("b", "b1", "cb1"))
    first.emit(added("a", "a2", "ca2"))
    first.drop()
    act(() => { window.dispatchEvent(new Event("online")) })
    const second = currentSocket()
    expect(second).not.toBe(first)
    second.open()

    expect(subscribes(second, "a")).toEqual([{ type: "subscribe", threadId: "a", cursor: "ca2" }])
    expect(subscribes(second, "b")).toEqual([{ type: "subscribe", threadId: "b", cursor: "cb1" }])
    second.emit(added("a", "a3", "ca3"))
    await waitForItems("a", ["a0", "a1", "a2", "a3"])
    await waitForItems("b", ["b0", "b1"])
    expect(itemReads).toEqual(["a", "b"])
  })

  it("re-reads items on resync and subscribes without a cursor, with no duplicate or missing items", async () => {
    persisted.set("r", [assistant("r0")])
    releases.push(liveThread("r").attach())
    const socket = currentSocket()
    if (socket.readyState !== FakeSocket.OPEN) socket.open()
    await waitForItems("r", ["r0"])
    socket.emit(added("r", "r1", "c1"))
    await waitForItems("r", ["r0", "r1"])

    // Events the client never saw before the cursor expired, then live events while the items are read again
    persisted.set("r", [assistant("r0"), assistant("r1"), assistant("r2"), assistant("r3")])
    holdItemReads = true
    socket.emit({ type: "resync", threadId: "r" })
    expect(subscribes(socket, "r").at(-1)).toEqual({ type: "subscribe", threadId: "r" })
    socket.emit(added("r", "r3", "c3"))
    socket.emit(added("r", "r4", "c4"))
    await vi.waitFor(() => expect(heldItemReads).toHaveLength(1))
    act(() => heldItemReads.splice(0).forEach((answer) => answer()))

    await waitForItems("r", ["r0", "r1", "r2", "r3", "r4"])
    expect(itemReads).toEqual(["r", "r"])
  })
})

describe("a reload whose items read failed", () => {
  /** Longer than any delay between two attempts. */
  const PAST_EVERY_RETRY_MS = 60_000

  /** Hold `threadId` with a first items read answering `status`; resolves with the release once the failure shows. */
  async function attachWithFailedRead(threadId: string, status: number): Promise<() => void> {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] })
    persisted.set(threadId, [assistant("i0")])
    itemReadFailures.push(status)
    const release = liveThread(threadId).attach()
    releases.push(release)
    if (currentSocket().readyState !== FakeSocket.OPEN) currentSocket().open()
    // Each poll advances the fake clock by the interval: too short to reach a retry
    await vi.waitFor(() => expect(liveThread(threadId).store.get().error).not.toBeNull(), { interval: 1 })
    expect(liveThread(threadId).store.get().isLoaded).toBe(false)
    expect(itemReads).toEqual([threadId])
    return release
  }

  it("loads by itself after a 503, with the events that arrived meanwhile and without its error", async () => {
    await attachWithFailedRead("down", 503)
    currentSocket().emit(added("down", "i1", "c1"))

    await vi.waitFor(() => expect(liveThread("down").store.get()).toMatchObject({ isLoaded: true, error: null }))
    expect(itemIds("down")).toEqual(["i0", "i1"])

    await vi.advanceTimersByTimeAsync(PAST_EVERY_RETRY_MS)
    expect(itemReads).toEqual(["down", "down"])
  })

  it("is not repeated after a 404", async () => {
    await attachWithFailedRead("missing", 404)
    await vi.advanceTimersByTimeAsync(PAST_EVERY_RETRY_MS)
    expect(itemReads).toEqual(["missing"])
  })

  it("is not repeated after the last release", async () => {
    const release = await attachWithFailedRead("left", 503)
    release()
    await vi.advanceTimersByTimeAsync(PAST_EVERY_RETRY_MS)
    expect(itemReads).toEqual(["left"])
  })

  it("is not repeated once a newer reload took over", async () => {
    await attachWithFailedRead("reread", 503)
    await liveThread("reread").reread()
    expect(liveThread("reread").store.get()).toMatchObject({ isLoaded: true, error: null })
    await vi.advanceTimersByTimeAsync(PAST_EVERY_RETRY_MS)
    expect(itemReads).toEqual(["reread", "reread"])
  })
})

describe("a seeded summary", () => {
  it("shows a new thread's summary before the first read, and never replaces a read one", () => {
    const seeded = { ...summary("seeded"), model: { harness: "pi", model: "seeded-model", thinking: "high" } }

    seedThreadSummary(seeded)
    seedThreadSummary({ ...seeded, title: "later" })

    expect(liveThread("seeded").store.get().summary).toEqual(seeded)
  })
})

describe("a transcript that opens with its newest page", () => {
  const timed = (id: string, minute: number): TranscriptItem => ({ ...assistant(id), at: `2026-01-01T00:0${minute}:00Z` } as TranscriptItem)
  /** Longer than the background read waits. */
  const BACKGROUND_WAIT_MS = 2_000

  async function openPaged(threadId: string) {
    pagedItems.set(threadId, [[timed("a", 1)], [timed("b", 2)], [timed("c", 3)]])
    const live = liveThread(threadId)
    releases.push(live.attach())
    if (currentSocket().readyState !== FakeSocket.OPEN) currentSocket().open()
    await waitForItems(threadId, ["c"])
    pageReads.length = 0
    itemReads.length = 0
    vi.useFakeTimers()
    return live
  }

  const answerHeldReads = () => {
    holdItemReads = false
    heldItemReads.splice(0).forEach((answer) => answer())
  }

  const update = (threadId: string, item: TranscriptItem, cursor: string, type = "item.updated") =>
    currentSocket().emit({ type: "event", threadId, event: { type, item, cursor, session: threadId, at } })

  afterEach(() => {
    answerHeldReads()
    itemReadFailures.length = 0
    vi.useRealTimers()
    Reflect.deleteProperty(document, "hidden")
  })

  it("reads the rest once in the background and keeps all of it over a reload", async () => {
    const live = await openPaged("rest")
    expect(live.store.get().thread.earlier).toEqual({ before: "c", toolNames: ["browser"] })
    live.loadInBackground()
    expect(pageReads).toEqual([])
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(pageReads).toEqual(["before=c&whole=true"])
    expect(itemIds("rest")).toEqual(["a", "b", "c"])
    expect(live.store.get().thread.earlier).toBeNull()

    pagedItems.get("rest")!.push([timed("d", 4)])
    await live.reread()
    expect(itemIds("rest")).toEqual(["a", "b", "c", "d"])
  })

  it("keeps what arrives during the read: new items and newer versions of old ones", async () => {
    const live = await openPaged("rest-live")
    holdItemReads = true
    live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    update("rest-live", { ...timed("b", 2), text: "changed" } as TranscriptItem, "1")
    update("rest-live", timed("d", 4), "2", "item.added")
    answerHeldReads()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(itemIds("rest-live")).toEqual(["a", "b", "c", "d"])
    expect(live.store.get().thread.transcript.items[1]).toMatchObject({ text: "changed" })
  })

  it("is not read for a thread closed again, and only once a hidden app is back in view", async () => {
    const live = await openPaged("rest-closed")
    live.loadInBackground()()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(itemReads).toEqual([])

    Object.assign(document, { hidden: true })
    live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(itemReads).toEqual([])
    Object.assign(document, { hidden: false })
    document.dispatchEvent(new Event("visibilitychange"))
    window.dispatchEvent(new Event("focus"))
    await vi.advanceTimersByTimeAsync(0)
    expect(itemIds("rest-closed")).toEqual(["a", "b", "c"])
    expect(itemReads).toHaveLength(1)
  })

  it("goes on for a second view when the one that began it closes, and ends with the last", async () => {
    const live = await openPaged("rest-views")
    holdItemReads = true
    const stopFirst = live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    const stopSecond = live.loadInBackground()
    stopFirst()
    answerHeldReads()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(itemIds("rest-views")).toEqual(["a", "b", "c"])
    stopSecond()

    const closed = await openPaged("rest-all-closed")
    holdItemReads = true
    const stops = [closed.loadInBackground(), closed.loadInBackground()]
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    stops.forEach((stop) => stop())
    answerHeldReads()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(itemIds("rest-all-closed")).toEqual(["c"])
  })

  it("is shared by a reader who asks for it meanwhile", async () => {
    const live = await openPaged("rest-shared")
    holdItemReads = true
    live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    const shown = live.loadEarlier()
    answerHeldReads()
    await shown
    expect(itemIds("rest-shared")).toEqual(["a", "b", "c"])
    expect(itemReads).toHaveLength(1)
  })

  it("fails silently; the reader's own request reads again, shows its failure and drops it once one succeeds", async () => {
    const live = await openPaged("rest-failed")
    itemReadFailures.push(500, 500)
    live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(itemReads).toHaveLength(1)
    expect(live.store.get().error).toBeNull()

    await live.loadEarlier()
    expect(live.store.get().error).not.toBeNull()
    await live.loadEarlier()
    expect(itemIds("rest-failed")).toEqual(["a", "b", "c"])
    expect(live.store.get().error).toBeNull()
  })

  it("is dropped by a reload meanwhile, which reads back to the first item loaded and leaves the rest to a new read", async () => {
    const live = await openPaged("rest-reload")
    const { earlier } = live.store.get().thread
    holdItemReads = true
    live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    const [answerOutdated] = heldItemReads.splice(0)
    holdItemReads = false
    // The live item opened a page of its own: one page from the end would no longer reach "c"
    pagedItems.get("rest-reload")!.push([timed("d", 4)])
    await live.reread()
    answerOutdated()
    await vi.advanceTimersByTimeAsync(0)
    expect(itemIds("rest-reload")).toEqual(["c", "d"])
    // The view starts a new read on a new `earlier`
    expect(live.store.get().thread.earlier).toEqual(earlier)
    expect(live.store.get().thread.earlier).not.toBe(earlier)

    await live.loadEarlier()
    expect(itemIds("rest-reload")).toEqual(["a", "b", "c", "d"])
  })
})
