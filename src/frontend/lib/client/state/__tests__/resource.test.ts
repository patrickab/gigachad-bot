// Shared backend values: one request for all readers, no stale answer kept, and which change reads which value again.
// @vitest-environment node
import { describe, expect, it, vi } from "vitest"
import type { ChangeEvent } from "../../streams/changes"
import { currentConnectionPool } from "../../http/connectionPool"
import { createResource, refresh, resetResources, resourceFamily, revalidateStale } from "../resource"

const feed = vi.hoisted(() => ({
  listeners: [] as ((event: ChangeEvent) => void)[], listProjects: vi.fn(), fileRootTree: vi.fn(), fetchWorktrees: vi.fn(),
  listChatHistories: vi.fn(async () => ({ files: [] as string[] })),
  fetchBranchMeta: vi.fn(async () => ({}) as Record<string, object>),
  fetchModels: vi.fn(), fetchBackendConfig: vi.fn(), fetchPrompts: vi.fn(),
}))
vi.mock("../../api", async (importOriginal) => ({
  ...await importOriginal<object>(),
  listProjects: feed.listProjects,
  fileRootTree: feed.fileRootTree,
  fetchWorktrees: feed.fetchWorktrees,
  listChatHistories: feed.listChatHistories,
  fetchBranchMeta: feed.fetchBranchMeta,
  fetchModels: feed.fetchModels,
  fetchBackendConfig: feed.fetchBackendConfig,
  fetchPrompts: feed.fetchPrompts,
}))
vi.mock("../../streams/changes", () => ({
  subscribeToChanges: (listener: (event: ChangeEvent) => void) => {
    feed.listeners.push(listener)
    return () => {}
  },
}))

/** A read whose requests the test settles by hand. */
function manualRead<T>() {
  const requests: { signal: AbortSignal; resolve: (value: T) => void; reject: (cause: unknown) => void }[] = []
  const read = vi.fn((signal: AbortSignal) => {
    const { promise, resolve, reject } = Promise.withResolvers<T>()
    requests.push({ signal, resolve, reject })
    return promise
  })
  return { read, requests }
}

describe("createResource", () => {
  it("shares one request between concurrent loads and stores its result", async () => {
    const { read, requests } = manualRead<number>()
    const resource = createResource(read)

    const first = resource.load()
    const second = resource.load()
    expect(read).toHaveBeenCalledOnce()
    requests[0].resolve(7)

    await expect(Promise.all([first, second])).resolves.toEqual([7, 7])
    expect(resource.get()).toBe(7)
  })

  it("keeps the request for the others when one caller aborts and cancels it once every caller did", async () => {
    const { read, requests } = manualRead<number>()
    const resource = createResource(read)
    const leaving = new AbortController()
    const staying = new AbortController()

    const left = resource.load(leaving.signal)
    const stayed = resource.load(staying.signal)
    leaving.abort(new Error("left"))
    await expect(left).rejects.toThrow("left")
    expect(requests[0].signal.aborted).toBe(false)
    requests[0].resolve(3)
    await expect(stayed).resolves.toBe(3)

    const alone = new AbortController()
    const abandoned = resource.load(alone.signal)
    alone.abort(new Error("gone"))
    await expect(abandoned).rejects.toThrow("gone")
    expect(requests[1].signal.aborted).toBe(true)
    expect(resource.get()).toBe(3)
  })

  it("re-reads on invalidate while subscribed and drops the value without subscribers", async () => {
    let reads = 0
    const resource = createResource(async () => ++reads)
    await resource.load()
    const listener = vi.fn()
    const unsubscribe = resource.subscribe(listener)

    resource.invalidate()
    expect(resource.get()).toBe(1)
    await vi.waitFor(() => expect(resource.get()).toBe(2))
    expect(listener).toHaveBeenCalledOnce()

    unsubscribe()
    resource.invalidate()
    expect(resource.get()).toBeUndefined()
    expect(reads).toBe(2)
  })

  it("notifies on set and lets only a read begun after it replace the stored value", async () => {
    const { read, requests } = manualRead<number>()
    const resource = createResource(read)
    const listener = vi.fn()
    resource.subscribe(listener)

    const earlier = resource.load()
    await Promise.resolve()
    resource.set(5)
    expect(listener).toHaveBeenCalledOnce()
    expect(resource.get()).toBe(5)

    requests[0].resolve(1)
    await vi.waitFor(() => expect(requests).toHaveLength(2))
    expect(requests[0].signal.aborted).toBe(false)
    expect(resource.get()).toBe(5)
    requests[1].resolve(6)
    await expect(earlier).resolves.toBe(6)
    expect(resource.get()).toBe(6)
    expect(listener).toHaveBeenCalledTimes(2)
  })

  it("reads once more for any number of invalidations during a read and gives every caller that answer", async () => {
    const { read, requests } = manualRead<number>()
    const resource = createResource(read)
    const first = resource.load()
    const second = resource.load()

    // One invalidation per task, as file events arrive
    for (let count = 0; count < 5; count += 1) {
      await Promise.resolve()
      resource.invalidate()
    }
    expect(read).toHaveBeenCalledOnce()
    expect(requests[0].signal.aborted).toBe(false)
    requests[0].resolve(1)
    await vi.waitFor(() => expect(requests).toHaveLength(2))
    requests[1].resolve(2)

    await expect(Promise.all([first, second])).resolves.toEqual([2, 2])
    expect(resource.get()).toBe(2)
    expect(read).toHaveBeenCalledTimes(2)
  })

  it("lets only an answer read after the latest invalidate or set become the value", async () => {
    const { requests, read } = manualRead<number>()
    const resource = createResource(read)
    const loaded = resource.load()
    requests[0].resolve(1)
    await loaded
    resource.subscribe(() => {})
    resource.invalidate()
    await Promise.resolve()

    resource.invalidate()
    requests[1].resolve(2)
    await vi.waitFor(() => expect(requests).toHaveLength(3))
    expect(resource.get()).toBe(1)
    await Promise.resolve()
    resource.set(3)
    const joined = resource.load()
    requests[2].resolve(4)
    await vi.waitFor(() => expect(requests).toHaveLength(4))
    expect(resource.get()).toBe(3)
    requests[3].resolve(5)
    await expect(joined).resolves.toBe(5)
    expect(resource.get()).toBe(5)
  })

  it("aborts and sends again an outdated request older than 15 s, it may hang on a dead connection", async () => {
    vi.useFakeTimers({ toFake: ["Date"] })
    try {
      const { read, requests } = manualRead<number>()
      const resource = createResource(read)
      const first = resource.load()
      await Promise.resolve()

      vi.setSystemTime(Date.now() + 15_001)
      resource.invalidate()
      expect(requests[0].signal.aborted).toBe(true)
      requests[1].resolve(2)
      await expect(first).resolves.toBe(2)
    } finally {
      vi.useRealTimers()
    }
  })

  it("replaces a hanging request by itself over a fresh connection, once, so a slow answer still arrives", async () => {
    vi.useFakeTimers()
    try {
      const { read, requests } = manualRead<number>()
      const loaded = createResource(read).load()
      const pool = currentConnectionPool()
      await vi.advanceTimersByTimeAsync(14_999)
      expect(requests).toHaveLength(1)

      await vi.advanceTimersByTimeAsync(1)
      expect(requests).toHaveLength(2)
      expect(requests[0].signal.aborted).toBe(true)
      expect(currentConnectionPool()).not.toBe(pool)

      await vi.advanceTimersByTimeAsync(60_000)
      expect(requests).toHaveLength(2)
      requests[1].resolve(2)
      await expect(loaded).resolves.toBe(2)
    } finally {
      vi.useRealTimers()
    }
  })

  it("rereads for a poll: a value never loaded too, not over a read under way, and in place of one that hangs", async () => {
    vi.useFakeTimers({ toFake: ["Date"] })
    try {
      const { read, requests } = manualRead<number>()
      const resource = createResource(read)

      resource.reread()
      expect(requests).toHaveLength(1)
      await Promise.resolve()
      resource.reread()
      requests[0].resolve(1)
      await vi.waitFor(() => expect(resource.get()).toBe(1))
      expect(requests).toHaveLength(1)

      resource.reread()
      vi.setSystemTime(Date.now() + 15_001)
      resource.reread()
      expect(requests[1].signal.aborted).toBe(true)
      requests[2].resolve(3)
      await vi.waitFor(() => expect(resource.get()).toBe(3))
      expect(requests).toHaveLength(3)
    } finally {
      vi.useRealTimers()
    }
  })

  it("rejects the callers of a superseded read when its follow-up fails, not when it fails itself", async () => {
    const { read, requests } = manualRead<number>()
    const resource = createResource(read)
    const first = resource.load()
    await Promise.resolve()

    resource.invalidate()
    requests[0].reject(new Error("dropped"))
    await vi.waitFor(() => expect(requests).toHaveLength(2))
    requests[1].reject(new Error("offline"))
    await expect(first).rejects.toThrow("offline")
    expect(resource.get()).toBeUndefined()
  })

  it("reads nothing on invalidate for a value nobody loaded, even while subscribed", () => {
    const read = vi.fn(async () => 1)
    const resource = createResource(read)
    resource.subscribe(() => {})

    resource.invalidate()
    expect(read).not.toHaveBeenCalled()
  })

  it("keeps its value and notifies nobody when a re-read answers the same, by its `same`", async () => {
    const { read, requests } = manualRead<{ names: string[] }>()
    const resource = createResource(read, { same: (a, b) => JSON.stringify(a) === JSON.stringify(b) })
    const listener = vi.fn()
    resource.subscribe(listener)
    const first = { names: ["a"] }
    const loaded = resource.load()
    requests[0].resolve(first)
    await loaded
    listener.mockClear()

    resource.invalidate()
    requests[1].resolve({ names: ["a"] })
    await resource.load()
    expect(resource.get()).toBe(first)
    expect(listener).not.toHaveBeenCalled()

    resource.invalidate()
    requests[2].resolve({ names: ["b"] })
    await resource.load()
    expect(resource.get()).toEqual({ names: ["b"] })
    expect(listener).toHaveBeenCalledOnce()
  })
})

describe("resourceFamily", () => {
  it("keeps one resource per key that reads with its key", async () => {
    const read = vi.fn(async (key: string) => key.length)
    const lengths = resourceFamily(read)

    expect(lengths("abc")).toBe(lengths("abc"))
    await expect(lengths("abc").load()).resolves.toBe(3)
    expect(read).toHaveBeenCalledWith("abc", expect.any(AbortSignal))
    expect(lengths("ab").get()).toBeUndefined()
  })
})

describe("refresh", () => {
  it("resolves once a subscribed value is read again and keeps it when the read fails", async () => {
    const { read, requests } = manualRead<number>()
    const resource = createResource(read)
    const loaded = resource.load()
    requests[0].resolve(1)
    await loaded
    resource.subscribe(() => {})

    const refreshed = refresh(resource)
    expect(read).toHaveBeenCalledTimes(2)
    expect(resource.get()).toBe(1)
    requests[1].resolve(2)
    await refreshed
    expect(resource.get()).toBe(2)

    read.mockRejectedValueOnce(new Error("offline"))
    await refresh(resource)
    expect(resource.get()).toBe(2)
  })

  it("drops an unsubscribed value without reading", async () => {
    const read = vi.fn(async () => 1)
    const resource = createResource(read)
    await resource.load()

    await refresh(resource)
    expect(resource.get()).toBeUndefined()
    expect(read).toHaveBeenCalledOnce()
  })
})

describe("revalidateStale", () => {
  it("reads a subscribed value again after its re-read failed, until one succeeds", async () => {
    const read = vi.fn<() => Promise<number>>().mockResolvedValueOnce(1).mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce(2)
    const resource = createResource(read)
    await resource.load()
    resource.subscribe(() => {})
    await refresh(resource)
    expect(resource.get()).toBe(1)

    revalidateStale()
    await vi.waitFor(() => expect(resource.get()).toBe(2))
    revalidateStale()
    expect(read).toHaveBeenCalledTimes(3)
  })
})

describe("a failed first load", () => {
  it.each([
    ["invalidate", (resource: { invalidate: () => void }) => resource.invalidate()],
    ["revalidateStale", () => revalidateStale()],
  ])("is repeated by %s while the value is subscribed", async (_name, readAgain) => {
    const read = vi.fn<() => Promise<number>>().mockRejectedValueOnce(new Error("offline")).mockResolvedValue(1)
    const resource = createResource(read)
    const unsubscribe = resource.subscribe(() => {})
    await expect(resource.load()).rejects.toThrow("offline")

    readAgain(resource)
    await vi.waitFor(() => expect(resource.get()).toBe(1))
    unsubscribe()
  })
})

describe("resetResources", () => {
  it("forgets every value, family members included", async () => {
    const single = createResource(async () => 1)
    const family = resourceFamily(async (key) => key)
    single.set(2)
    await family("kept").load()

    resetResources()
    expect(single.get()).toBeUndefined()
    expect(family("kept").get()).toBeUndefined()
  })
})

describe("revalidateMounts", () => {
  it("reads mount trees and worktrees again and replaces only a changed one", async () => {
    const { revalidateMounts, rootTreeKey, rootTreeResource, worktreesResource } = await import("../resources")
    const tree = (name: string) => ({ tree: [{ name, path: `/repo/${name}` }] })
    const worktrees = (branch: string) => ({ worktrees: [{ path: "/repo", branch }] })
    feed.fileRootTree.mockImplementation(async () => tree("a.md"))
    feed.fetchWorktrees.mockImplementation(async () => worktrees("main"))
    const members = [rootTreeResource(rootTreeKey()), worktreesResource("/repo")]
    const held = await Promise.all(members.map((member) => member.load()))
    const listener = vi.fn()
    members.forEach((member) => member.subscribe(listener))
    const revalidate = async () => {
      revalidateMounts()
      await Promise.all(members.map((member) => member.load()))
    }

    await revalidate()
    expect(feed.fileRootTree).toHaveBeenCalledTimes(2)
    expect(feed.fetchWorktrees).toHaveBeenCalledTimes(2)
    members.forEach((member, index) => expect(member.get()).toBe(held[index]))
    expect(listener).not.toHaveBeenCalled()

    feed.fileRootTree.mockImplementation(async () => tree("b.md"))
    feed.fetchWorktrees.mockImplementation(async () => worktrees("feature"))
    await revalidate()
    expect(members.map((member) => member.get())).toEqual([tree("b.md").tree, worktrees("feature")])
    expect(listener).toHaveBeenCalledTimes(2)
  })

  it("reads the worktrees of the changed checkout alone", async () => {
    const { revalidateCheckout, worktreesKey, worktreesResource } = await import("../resources")
    feed.fetchWorktrees.mockImplementation(async () => ({ worktrees: [] }))
    const members = ["/a", worktreesKey("/b", "/b-side"), "/c"].map((key) => worktreesResource(key))
    await Promise.all(members.map((member) => member.load()))
    members.forEach((member) => member.subscribe(() => {}))
    feed.fetchWorktrees.mockClear()

    revalidateCheckout("/b", "/b-side")
    revalidateCheckout("/c", "/c")
    expect(feed.fetchWorktrees.mock.calls).toEqual([["/b", "/b-side"], ["/c", undefined]])
  })
})

describe("historiesResource", () => {
  it.each([
    { change: "a new loose chat", key: "chat/new.json", operation: "write", reads: 2 },
    { change: "a new project chat", key: "chat/p/new.json", operation: "write", reads: 2 },
    { change: "a moved chat", key: "chat/loose.json", operation: "move", reads: 2 },
    { change: "a deleted chat", key: "chat/p/tab.json", operation: "delete", reads: 2 },
    { change: "an autosaved loose chat", key: "chat/loose.json", operation: "write", reads: 1 },
    { change: "an autosaved project chat", key: "chat/p/tab.json", operation: "write", reads: 1 },
  ] as const)("is read $reads time(s) in all after $change", async ({ key, operation, reads }) => {
    const { historiesResource, watchDocumentLists } = await import("../resources")
    feed.listChatHistories.mockClear().mockResolvedValue({ files: ["loose.json"] })
    feed.fetchBranchMeta.mockResolvedValue({ "loose.json": {}, "p/tab.json": {} })
    const stop = watchDocumentLists()
    const unsubscribe = historiesResource.subscribe(() => {})
    await historiesResource.load()

    for (const listener of feed.listeners) {
      listener({ seq: 1, resource_kind: "document", resource_key: key, version: null, operation, device_id: null })
    }
    // A re-read sends its request at once, so none is missed here.
    expect(feed.listChatHistories).toHaveBeenCalledTimes(reads)
    unsubscribe()
    stop()
  })
})

describe("models and prompts", () => {
  it.each([
    { key: "model/model-providers.yaml", read: ["modelsResource", "backendConfigResource"] },
    { key: "prompt/tutor.md", read: ["promptsResource"] },
  ] as const)("are read again after a change of $key", async ({ key, read }) => {
    const resources = await import("../resources")
    let version = 0
    for (const fetch of [feed.fetchModels, feed.fetchBackendConfig, feed.fetchPrompts]) fetch.mockImplementation(async () => ++version)
    const stop = resources.watchDocumentLists()
    const held = read.map((name) => resources[name])
    const unsubscribes = held.map((resource) => resource.subscribe(() => {}))
    await Promise.all(held.map((resource) => resource.load()))
    const before = held.map((resource) => resource.get())

    for (const listener of feed.listeners) {
      listener({ seq: 1, resource_kind: "document", resource_key: key, version: null, operation: "write", device_id: null })
    }
    await vi.waitFor(() => held.forEach((resource, index) => expect(resource.get()).not.toBe(before[index])))
    unsubscribes.forEach((unsubscribe) => unsubscribe())
    stop()
  })
})

describe("projectsResource", () => {
  it("reads the projects again when the project catalog changes", async () => {
    const { projectsResource, watchDocumentLists } = await import("../resources")
    feed.listProjects.mockResolvedValueOnce([]).mockResolvedValueOnce([{ slug: "p", name: "P", tabs: [] }])
    const stop = watchDocumentLists()
    await projectsResource.load()
    projectsResource.subscribe(() => {})

    for (const listener of feed.listeners) {
      listener({ seq: 1, resource_kind: "document", resource_key: "chat/projects-meta.json", version: null, operation: "write", device_id: null })
    }
    await vi.waitFor(() => expect(projectsResource.get()).toEqual([{ slug: "p", name: "P", tabs: [] }]))
    stop()
  })
  it("reads each project's folder again after a mount is added or removed", async () => {
    const { projectsResource, watchDocumentLists } = await import("../resources")
    const project = (folder: string | null) => ({ slug: "p", name: "P", tabs: [], folder })
    feed.listProjects.mockReset().mockResolvedValueOnce([project(null)]).mockResolvedValueOnce([project("/mounts/p")])
    const stop = watchDocumentLists()
    projectsResource.subscribe(() => {})
    await projectsResource.load()

    for (const listener of feed.listeners) {
      listener({ seq: 1, resource_kind: "vault_root", resource_key: "/mounts/p", version: null, operation: "write", device_id: null })
    }
    await vi.waitFor(() => expect(projectsResource.get()).toEqual([project("/mounts/p")]))
    stop()
  })
  it("reads the projects once at startup and again on every later histories read", async () => {
    const { historiesResource, projectsResource, watchDocumentLists } = await import("../resources")
    feed.listProjects.mockReset().mockResolvedValue([])
    const stop = watchDocumentLists()
    projectsResource.subscribe(() => {})
    await projectsResource.load()

    await historiesResource.load()
    expect(feed.listProjects).toHaveBeenCalledOnce()
    await refresh(historiesResource)
    await vi.waitFor(() => expect(feed.listProjects).toHaveBeenCalledTimes(2))
    stop()
  })
})
