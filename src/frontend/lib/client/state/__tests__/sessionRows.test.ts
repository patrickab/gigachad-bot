// The session lists against a faked API and thread socket: what a change re-reads, and what makes a list read whole again.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { ThreadSummary } from "@/lib/domain/threads"
import type { SocketObserver } from "../../streams/threadSocket"
import { sessionRowsResource, watchSessionRows } from "../sessionRows"
import { resetResources } from "../resource"
import { harnessesResource } from "../threadLists"
import { backendConfigResource } from "../resources"

const backend = vi.hoisted(() => ({
  threads: new Map<string, unknown>(),
  reads: [] as (readonly string[] | null)[],
  observer: null as SocketObserver | null,
  isOpen: true,
  fetchHarnesses: vi.fn<() => Promise<unknown[]>>(),
}))

vi.mock("../../api", () => ({
  fetchHarnesses: backend.fetchHarnesses,
  fetchThreads: async (threadIds?: string[]) => {
    backend.reads.push(threadIds ?? null)
    return [...backend.threads].filter(([id]) => threadIds?.includes(id) ?? true).map(([, thread]) => thread)
  },
}))
vi.mock("../../streams/threadSocket", () => ({
  isThreadSocketOpen: () => backend.isOpen,
  observeThreadSocket: (observer: SocketObserver) => { backend.observer = observer; return () => {} },
}))

function put(threadId: string, title: string, minute: number, extra: Partial<ThreadSummary> = {}) {
  const updatedAt = new Date(Date.UTC(2026, 0, 1, 0, minute)).toISOString()
  backend.threads.set(threadId, { threadId, title, updatedAt, cwd: "/app", pinned: false, status: "idle", ...extra } as Partial<ThreadSummary>)
}

const titles = () => sessionRowsResource.get()?.map((row) => row.title)
let stops: (() => void)[] = []

async function watchList() {
  stops = [sessionRowsResource.subscribe(() => {}), watchSessionRows()]
  await sessionRowsResource.load()
}

beforeEach(async () => {
  Object.assign(backend, { reads: [], isOpen: true })
  backendConfigResource.set({ host_access: true } as Parameters<typeof backendConfigResource.set>[0])
  backend.threads.clear()
  put("a", "A", 1)
  put("b", "B", 2)
})

afterEach(() => {
  for (const stop of stops) stop()
})

it("re-reads only the announced threads, also when one of them is gone", async () => {
  await watchList()
  expect(titles()).toEqual(["B", "A"])
  put("a", "A changed", 3)
  backend.observer!.onThreadsChanged!(["a"])
  await vi.waitFor(() => expect(titles()).toEqual(["A changed", "B"]))
  backend.threads.delete("b")
  backend.observer!.onThreadsChanged!(["b"])
  await vi.waitFor(() => expect(titles()).toEqual(["A changed"]))
  expect(backend.reads).toEqual([null, ["a"], ["b"]])
})

it("loses no thread announced while another change is read", async () => {
  await watchList()
  put("a", "A2", 3)
  backend.observer!.onThreadsChanged!(["a"])
  await Promise.resolve()
  put("b", "B2", 4)
  backend.observer!.onThreadsChanged!(["b"])
  await vi.waitFor(() => expect(titles()).toEqual(["B2", "A2"]))
})

it("reads the whole list for a thread it does not hold and after a dropped socket", async () => {
  await watchList()
  put("c", "C", 5)
  backend.observer!.onThreadsChanged!(["c"])
  await vi.waitFor(() => expect(titles()).toEqual(["C", "B", "A"]))
  backend.observer!.onOpen!()
  await vi.waitFor(() => expect(backend.reads).toEqual([null, null, null]))
})

it("reads harnesses again whose first read failed once the thread socket opens", async () => {
  backend.fetchHarnesses.mockRejectedValueOnce(new Error("offline")).mockResolvedValue([])
  await watchList()
  stops.push(harnessesResource.subscribe(() => {}))
  await expect(harnessesResource.load()).rejects.toThrow("offline")
  backend.observer!.onOpen!()
  await vi.waitFor(() => expect(harnessesResource.get()).toEqual([]))
})

it("reads the whole list when an import changed: its original may be hidden or listed again", async () => {
  put("i", "Import", 3, { imported: { harness: "pi" } as unknown as ThreadSummary["imported"] })
  await watchList()
  backend.threads.delete("i")
  put("o", "Original", 4)
  backend.observer!.onThreadsChanged!(["i"])
  await vi.waitFor(() => expect(titles()).toEqual(["Original", "B", "A"]))
})

it("reads the whole list again when its last read could have missed an announcement", async () => {
  backend.isOpen = false
  await watchList()
  backend.isOpen = true
  put("b", "B changed unheard", 6)
  backend.observer!.onThreadsChanged!(["a"])
  await vi.waitFor(() => expect(titles()).toEqual(["B changed unheard", "A"]))
  expect(backend.reads).toEqual([null, null])
})

it("shows a change made before the config granted the socket, whether the socket opens then or was open already", async () => {
  for (const wasOpen of [false, true]) {
    resetResources()
    Object.assign(backend, { observer: null, isOpen: wasOpen })
    put("a", "A", 1)
    await watchList()
    expect(backend.observer).toBeNull()
    put("a", "A changed unheard", 7)
    backendConfigResource.set({ host_access: true } as Parameters<typeof backendConfigResource.set>[0])
    if (!wasOpen) {
      backend.isOpen = true
      backend.observer!.onOpen!()
    }
    await vi.waitFor(() => expect(titles()).toEqual(["A changed unheard", "B"]))
    for (const stop of stops) stop()
  }
})
