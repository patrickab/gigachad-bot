// The shared thread socket against a fake backend: resubscribe with the last cursor after a reconnect, re-read on resync,
// retry of a failed reload.
// @vitest-environment node
import { act } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import {
  addThread, backend, type EventBody, holdAnswers, installFakeThreadBackend, resetFakeThreadBackend, socket, threadReads,
} from "@/__tests__/threadBackend"
import { assistantItem, AT, threadSummary } from "@/__tests__/threadFixtures"
import type { TranscriptItem } from "@/lib/domain/threads"
import { liveThread, seedThreadSummary } from "../liveThread"

const assistant = (id: string) => assistantItem(id, "turn-1", id)
const added = (id: string): EventBody => ({ type: "item.added", item: assistant(id) })

function itemIds(threadId: string): string[] {
  const { transcript } = liveThread(threadId).store.get().thread
  return [...transcript.items, ...(transcript.streaming ? [transcript.streaming] : [])].map((item) => item.itemId)
}

async function waitForItems(threadId: string, expected: string[]) {
  await vi.waitFor(() => expect(itemIds(threadId)).toEqual(expected))
}

const releases: (() => void)[] = []

/** Hold `threadId` on the open socket until the test's end or the returned release. */
function attach(threadId: string): () => void {
  const release = liveThread(threadId).attach()
  releases.push(release)
  socket()
  return release
}

/** Fail the next item reads with `statuses`, one each. */
function failItemReads(...statuses: number[]) {
  backend.answers.set("GET /items", (kitAnswer) => {
    const status = statuses.shift()
    return status ? new Response("down", { status }) : kitAnswer
  })
}

beforeAll(() => installFakeThreadBackend())

afterEach(() => {
  releases.splice(0).forEach((release) => release())
  resetFakeThreadBackend()
  vi.useRealTimers()
})

describe("the thread socket", () => {
  it("resubscribes each thread with its last cursor after a reconnect, without re-reading items", async () => {
    addThread("a", { items: [assistant("a0")] })
    addThread("b", { items: [assistant("b0")] })
    attach("a")
    attach("b")
    const first = socket()
    expect(first.subscriptionsOf("a")).toEqual([{ type: "subscribe", threadId: "a" }])
    await waitForItems("a", ["a0"])
    await waitForItems("b", ["b0"])

    first.emit("a", added("a1"))
    const lastOfB = first.emit("b", added("b1"))
    const lastOfA = first.emit("a", added("a2"))
    first.drop()
    act(() => { window.dispatchEvent(new Event("online")) })
    const second = socket()
    expect(second).not.toBe(first)

    expect(second.subscriptionsOf("a")).toEqual([{ type: "subscribe", threadId: "a", cursor: lastOfA.cursor }])
    expect(second.subscriptionsOf("b")).toEqual([{ type: "subscribe", threadId: "b", cursor: lastOfB.cursor }])
    second.emit("a", added("a3"))
    await waitForItems("a", ["a0", "a1", "a2", "a3"])
    await waitForItems("b", ["b0", "b1"])
    expect(threadReads("/items")).toEqual(["a", "b"])
  })

  it("re-reads items on resync and subscribes without a cursor, with no duplicate or missing items", async () => {
    const thread = addThread("r", { items: [assistant("r0")] })
    attach("r")
    await waitForItems("r", ["r0"])
    socket().emit("r", added("r1"))
    await waitForItems("r", ["r0", "r1"])

    // Events the client never saw before the cursor expired, then live events while the items are read again
    thread.items = ["r0", "r1", "r2", "r3"].map(assistant)
    const answerItems = holdAnswers("GET /items")
    socket().frame({ type: "resync", threadId: "r" })
    expect(socket().subscriptionsOf("r").at(-1)).toEqual({ type: "subscribe", threadId: "r" })
    socket().emit("r", added("r3"))
    socket().emit("r", added("r4"))
    await vi.waitFor(() => expect(threadReads("/items")).toEqual(["r", "r"]))
    answerItems()

    await waitForItems("r", ["r0", "r1", "r2", "r3", "r4"])
    expect(threadReads("/items")).toEqual(["r", "r"])
  })
})

describe("a reload whose items read failed", () => {
  /** Longer than any delay between two attempts. */
  const PAST_EVERY_RETRY_MS = 60_000

  /** Hold `threadId` with a first items read answering `status`; resolves with the release once the failure shows. */
  async function attachWithFailedRead(threadId: string, status: number): Promise<() => void> {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] })
    addThread(threadId, { items: [assistant("i0")] })
    failItemReads(status)
    const release = attach(threadId)
    // Each poll advances the fake clock by the interval: too short to reach a retry
    await vi.waitFor(() => expect(liveThread(threadId).store.get().error).not.toBeNull(), { interval: 1 })
    expect(liveThread(threadId).store.get().isLoaded).toBe(false)
    expect(threadReads("/items")).toEqual([threadId])
    return release
  }

  it("loads by itself after a 503, with the events that arrived meanwhile and without its error", async () => {
    await attachWithFailedRead("down", 503)
    socket().emit("down", added("i1"))

    await vi.waitFor(() => expect(liveThread("down").store.get()).toMatchObject({ isLoaded: true, error: null }))
    expect(itemIds("down")).toEqual(["i0", "i1"])

    await vi.advanceTimersByTimeAsync(PAST_EVERY_RETRY_MS)
    expect(threadReads("/items")).toEqual(["down", "down"])
  })

  it("is not repeated after a 404", async () => {
    await attachWithFailedRead("missing", 404)
    await vi.advanceTimersByTimeAsync(PAST_EVERY_RETRY_MS)
    expect(threadReads("/items")).toEqual(["missing"])
  })

  it("is not repeated after the last release", async () => {
    const release = await attachWithFailedRead("left", 503)
    release()
    await vi.advanceTimersByTimeAsync(PAST_EVERY_RETRY_MS)
    expect(threadReads("/items")).toEqual(["left"])
  })

  it("is not repeated once a newer reload took over", async () => {
    await attachWithFailedRead("reread", 503)
    await liveThread("reread").reread()
    expect(liveThread("reread").store.get()).toMatchObject({ isLoaded: true, error: null })
    await vi.advanceTimersByTimeAsync(PAST_EVERY_RETRY_MS)
    expect(threadReads("/items")).toEqual(["reread", "reread"])
  })
})

describe("a seeded summary", () => {
  it("shows a new thread's summary before the first read, and never replaces a read one", () => {
    const seeded = threadSummary("seeded", { model: { harness: "pi", model: "seeded-model", thinking: "high" } })

    seedThreadSummary(seeded)
    seedThreadSummary({ ...seeded, title: "later" })

    expect(liveThread("seeded").store.get().summary).toEqual(seeded)
  })
})

describe("a transcript that opens with its newest page", () => {
  const timed = (item: TranscriptItem, minute: number): TranscriptItem => ({ ...item, at: `2026-01-01T00:0${minute}:00Z` })
  const FIRST: TranscriptItem = { id: "a", turn: "turn-1", at: AT, type: "tool_call", callId: "a", name: "browser", input: {} }
  /** Longer than the background read waits. */
  const BACKGROUND_WAIT_MS = 2_000

  async function openPaged(threadId: string) {
    const thread = addThread(threadId, { items: [timed(FIRST, 1), timed(assistant("b"), 2), timed(assistant("c"), 3)], pageSize: 1 })
    attach(threadId)
    await waitForItems(threadId, ["c"])
    backend.requests.length = 0
    vi.useFakeTimers()
    return { live: liveThread(threadId), thread }
  }

  const itemQueries = () => backend.requests.filter(({ path }) => path.endsWith("/items")).map(({ query }) => query)

  afterEach(() => {
    vi.useRealTimers()
    Reflect.deleteProperty(document, "hidden")
  })

  it("reads the rest once in the background and keeps all of it over a reload", async () => {
    const { live, thread } = await openPaged("rest")
    expect(live.store.get().thread.earlier).toEqual({ before: "c", toolNames: ["browser"] })
    live.loadInBackground()
    expect(itemQueries()).toEqual([])
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(itemQueries()).toEqual(["before=c&whole=true"])
    expect(itemIds("rest")).toEqual(["a", "b", "c"])
    expect(live.store.get().thread.earlier).toBeNull()

    thread.items.push(timed(assistant("d"), 4))
    await live.reread()
    expect(itemIds("rest")).toEqual(["a", "b", "c", "d"])
  })

  it("keeps what arrives during the read: new items and newer versions of old ones", async () => {
    const { live } = await openPaged("rest-live")
    const answerItems = holdAnswers("GET /items")
    live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    socket().emit("rest-live", { type: "item.updated", item: timed(assistantItem("b", "turn-1", "changed"), 2) })
    socket().emit("rest-live", { type: "item.added", item: timed(assistant("d"), 4) })
    answerItems()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(itemIds("rest-live")).toEqual(["a", "b", "c", "d"])
    expect(live.store.get().thread.transcript.items[1]).toMatchObject({ text: "changed" })
  })

  it("is not read for a thread closed again, and only once a hidden app is back in view", async () => {
    const { live } = await openPaged("rest-closed")
    live.loadInBackground()()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(threadReads("/items")).toEqual([])

    Object.assign(document, { hidden: true })
    live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(threadReads("/items")).toEqual([])
    Object.assign(document, { hidden: false })
    document.dispatchEvent(new Event("visibilitychange"))
    window.dispatchEvent(new Event("focus"))
    await vi.advanceTimersByTimeAsync(0)
    expect(itemIds("rest-closed")).toEqual(["a", "b", "c"])
    expect(threadReads("/items")).toHaveLength(1)
  })

  it("goes on for a second view when the one that began it closes, and ends with the last", async () => {
    const { live } = await openPaged("rest-views")
    const answerItems = holdAnswers("GET /items")
    const stopFirst = live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    const stopSecond = live.loadInBackground()
    stopFirst()
    answerItems()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(itemIds("rest-views")).toEqual(["a", "b", "c"])
    stopSecond()

    const { live: closed } = await openPaged("rest-all-closed")
    const answerClosed = holdAnswers("GET /items")
    const stops = [closed.loadInBackground(), closed.loadInBackground()]
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    stops.forEach((stop) => stop())
    answerClosed()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(itemIds("rest-all-closed")).toEqual(["c"])
  })

  it("is shared by a reader who asks for it meanwhile", async () => {
    const { live } = await openPaged("rest-shared")
    const answerItems = holdAnswers("GET /items")
    live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    const shown = live.loadEarlier()
    answerItems()
    await shown
    expect(itemIds("rest-shared")).toEqual(["a", "b", "c"])
    expect(threadReads("/items")).toHaveLength(1)
  })

  it("fails silently; the reader's own request reads again, shows its failure and drops it once one succeeds", async () => {
    const { live } = await openPaged("rest-failed")
    failItemReads(500, 500)
    live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    expect(threadReads("/items")).toHaveLength(1)
    expect(live.store.get().error).toBeNull()

    await live.loadEarlier()
    expect(live.store.get().error).not.toBeNull()
    await live.loadEarlier()
    expect(itemIds("rest-failed")).toEqual(["a", "b", "c"])
    expect(live.store.get().error).toBeNull()
  })

  it("is dropped by a reload meanwhile, which reads back to the first item loaded and leaves the rest to a new read", async () => {
    const { live, thread } = await openPaged("rest-reload")
    const { earlier } = live.store.get().thread
    const answerOutdated = holdAnswers("GET /items")
    live.loadInBackground()
    await vi.advanceTimersByTimeAsync(BACKGROUND_WAIT_MS)
    backend.answers.delete("GET /items")
    // The live item opened a page of its own: one page from the end would no longer reach "c"
    thread.items.push(timed(assistant("d"), 4))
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
