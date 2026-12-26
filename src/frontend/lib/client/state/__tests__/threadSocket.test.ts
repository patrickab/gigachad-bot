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
/** The items of threads answered page by page, oldest page first. */
/** The query of each read of a paged transcript. */
const pageReads: string[] = []
const pagedItems = new Map<string, TranscriptItem[][]>()
const heldItemReads: (() => void)[] = []
let holdItemReads = false
const itemReads: string[] = []
/** The statuses the next item reads fail with, one each. */
const itemReadFailures: number[] = []

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL): Promise<Response> {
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

describe("a transcript read in pages", () => {
  const timed = (id: string, minute: number): TranscriptItem => ({ ...assistant(id), at: `2026-01-01T00:0${minute}:00Z` } as TranscriptItem)

  it("puts older pages in front, keeps them over a reload and drops changes of items not loaded", async () => {
    const threadId = "paged"
    pagedItems.set(threadId, [[timed("a", 1)], [timed("b", 2)], [timed("c", 3)]])
    const live = liveThread(threadId)
    releases.push(live.attach())
    if (currentSocket().readyState !== FakeSocket.OPEN) currentSocket().open()
    await waitForItems(threadId, ["c"])
    expect(live.store.get().thread.earlier).toEqual({ before: "c", toolNames: ["browser"] })

    await live.loadEarlier()
    expect(itemIds(threadId)).toEqual(["b", "c"])

    const event = { type: "item.updated", item: timed("a", 1), cursor: "9", session: threadId, at }
    currentSocket().emit({ type: "event", threadId, event })
    currentSocket().emit({ type: "event", threadId, event: { ...event, type: "item.added", item: timed("d", 4), cursor: "10" } })
    await waitForItems(threadId, ["b", "c", "d"])

    // The live item opened a page of its own: two pages from the end would no longer reach "b"
    pagedItems.set(threadId, [[timed("a", 1)], [timed("b", 2)], [timed("c", 3)], [timed("d", 4)]])
    await live.reread()
    expect(itemIds(threadId)).toEqual(["b", "c", "d"])

    await live.loadEarlier({ all: true })
    expect(itemIds(threadId)).toEqual(["a", "b", "c", "d"])
    expect(live.store.get().thread.earlier).toBeNull()

    pagedItems.set(threadId, [[timed("a", 1)], [timed("b", 2)], [timed("c", 3)], [timed("d", 4)], [timed("e", 5)]])
    await live.reread()
    expect(itemIds(threadId)).toEqual(["a", "b", "c", "d", "e"])
  })

  it("reads everything left at once, and drops a failure once a later read succeeds", async () => {
    const threadId = "paged-whole"
    pagedItems.set(threadId, [[timed("a", 1)], [timed("b", 2)], [timed("c", 3)], [timed("d", 4)]])
    const live = liveThread(threadId)
    releases.push(live.attach())
    if (currentSocket().readyState !== FakeSocket.OPEN) currentSocket().open()
    await waitForItems(threadId, ["d"])

    itemReadFailures.push(500)
    await live.loadEarlier()
    expect(live.store.get().error).not.toBeNull()

    pageReads.length = 0
    await live.loadEarlier({ all: true })
    expect(itemIds(threadId)).toEqual(["a", "b", "c", "d"])
    expect(pageReads).toEqual(["before=d&whole=true"])
    expect(live.store.get().error).toBeNull()
  })
})

describe("an older page read ahead", () => {
  const timed = (id: string, minute: number): TranscriptItem => ({ ...assistant(id), at: `2026-01-01T00:0${minute}:00Z` } as TranscriptItem)

  async function openPaged(threadId: string) {
    pagedItems.set(threadId, [[timed("a", 1)], [timed("b", 2)], [timed("c", 3)], [timed("d", 4)]])
    const live = liveThread(threadId)
    releases.push(live.attach())
    if (currentSocket().readyState !== FakeSocket.OPEN) currentSocket().open()
    await waitForItems(threadId, ["d"])
    pageReads.length = 0
    itemReads.length = 0
    return live
  }

  const answerHeldReads = () => {
    holdItemReads = false
    heldItemReads.splice(0).forEach((answer) => answer())
  }

  it("is not read for a reader who never scrolled up, also after an older page was asked for", async () => {
    const live = await openPaged("ahead-none")
    expect(itemReads).toEqual([])
    await live.loadEarlier()
    expect(pageReads).toEqual(["before=d"])
  })

  it("is read once and held, then shown without a request of its own while the next is read", async () => {
    const live = await openPaged("ahead-held")
    live.readAhead()
    live.readAhead()
    await vi.waitFor(() => expect(pageReads).toEqual(["before=d"]))
    expect(itemIds("ahead-held")).toEqual(["d"])

    holdItemReads = true
    await live.loadEarlier()
    expect(itemIds("ahead-held")).toEqual(["c", "d"])
    expect(itemReads).toHaveLength(2)
    answerHeldReads()
    await vi.waitFor(() => expect(pageReads).toEqual(["before=d", "before=c"]))
  })

  it("is awaited by a request made while it is on its way", async () => {
    const live = await openPaged("ahead-shared")
    holdItemReads = true
    live.readAhead()
    const shown = live.loadEarlier()
    expect(itemReads).toHaveLength(1)
    answerHeldReads()
    await shown
    expect(itemIds("ahead-shared")).toEqual(["c", "d"])
    expect(pageReads.filter((query) => query === "before=d")).toHaveLength(1)
  })

  it("shows the changes of its items that arrived while it was held", async () => {
    const threadId = "ahead-changed"
    const live = await openPaged(threadId)
    live.readAhead()
    await vi.waitFor(() => expect(pageReads).toEqual(["before=d"]))
    const item = { ...timed("c", 3), text: "changed" }
    currentSocket().emit({ type: "event", threadId, event: { type: "item.updated", item, cursor: "1", session: threadId, at } })
    await live.loadEarlier()
    expect(itemIds(threadId)).toEqual(["c", "d"])
    expect(live.store.get().thread.transcript.items[0]).toMatchObject({ text: "changed" })
  })

  it("is discarded by a reload, held or still on its way", async () => {
    const live = await openPaged("ahead-reload")
    live.readAhead()
    await vi.waitFor(() => expect(pageReads).toEqual(["before=d"]))
    await live.reread()
    pageReads.length = 0
    holdItemReads = true
    live.readAhead()
    const [answerOutdated] = heldItemReads.splice(0)
    holdItemReads = false
    await live.reread()
    // Changed on the server since: only a page read after the reload holds it
    pagedItems.set("ahead-reload", [[timed("a", 1)], [timed("b", 2)], [timed("c", 3), timed("c2", 3)], [timed("d", 4)]])
    await live.loadEarlier()
    expect(itemIds("ahead-reload")).toEqual(["c", "c2", "d"])
    answerOutdated()
    await vi.waitFor(() => expect(pageReads.at(-1)).toBe("before=d"))
    expect(itemIds("ahead-reload")).toEqual(["c", "c2", "d"])
  })

  it("is discarded when everything left is read", async () => {
    const live = await openPaged("ahead-all")
    live.readAhead()
    await vi.waitFor(() => expect(pageReads).toEqual(["before=d"]))
    await live.loadEarlier({ all: true })
    expect(itemIds("ahead-all")).toEqual(["a", "b", "c", "d"])
    expect(pageReads).toEqual(["before=d", "before=d&whole=true"])
  })

  it("fails silently and is not repeated by scrolling on; the reader's own request reads again and shows its failure", async () => {
    const live = await openPaged("ahead-failed")
    itemReadFailures.push(500, 500)
    live.readAhead()
    // Lets the failure settle
    await new Promise((resolve) => setTimeout(resolve))
    live.readAhead()
    expect(itemReads).toHaveLength(1)
    expect(live.store.get().error).toBeNull()

    await live.loadEarlier()
    expect(itemReads).toHaveLength(2)
    expect(live.store.get().error).not.toBeNull()
    await live.loadEarlier()
    expect(itemIds("ahead-failed")).toEqual(["c", "d"])
    expect(live.store.get().error).toBeNull()
  })
})
