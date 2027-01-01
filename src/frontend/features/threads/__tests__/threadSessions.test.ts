// The session lists: their order, forks, status marks and changes, and the config read that lets them go live.
import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { FakeSocket, stubFakeSocket } from "@/__tests__/fakeSocket"
import { threadSummary } from "@/__tests__/threadFixtures"
import type { ThreadSummary } from "@/lib/domain/threads"
import {
  archiveSessionRow, backendConfigResource, deleteSessionRow, loadBackendConfigAtStart, markThreadRead, sessionForest, sessionRows, threadOfSession, type SessionNode,
} from "@/lib/client"
import { sessionGroupMark, sessionStatusMark, useSessionRows, useSessionStatuses } from "../threadSessions"
import type { SessionState } from "@/components/ui/SessionDot"

const thread = (threadId: string, updatedAt: string, extra: Partial<ThreadSummary> = {}) => threadSummary(threadId, { updatedAt, ...extra })

const backend = { threads: [] as ThreadSummary[], queries: [] as string[], isListHanging: false, isSubagentsHanging: false, hasHostAccess: true, isConfigFailing: false, configFailure: 502, isConfigHanging: false }

function json(value: unknown): Response {
  return new Response(JSON.stringify(value), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL | Request, init?: RequestInit): Promise<Response> {
  const request = input instanceof Request ? input : new Request(new URL(String(input), "http://localhost"), init)
  const url = new URL(request.url)
  backend.queries.push(`${url.pathname}${url.search}`)
  if (url.pathname.endsWith("/config")) {
    if (backend.isConfigFailing) return new Response("", { status: backend.configFailure })
    return backend.isConfigHanging ? new Promise(() => {}) : json({ host_access: backend.hasHostAccess })
  }
  if (url.pathname.endsWith("/threads/subagents")) return backend.isSubagentsHanging ? new Promise(() => {}) : json([])
  if (url.pathname.endsWith("/threads")) return backend.isListHanging ? new Promise(() => {}) : json(backend.threads)
  if (request.method === "DELETE" || url.pathname.endsWith("/archive")) return json({})
  throw new Error(`Unexpected request ${url.pathname}`)
}

beforeAll(() => { vi.stubGlobal("fetch", vi.fn(fakeFetch)) })

beforeEach(() => stubFakeSocket())

afterEach(() => {
  backend.threads = []
  backend.queries = []
  backend.isListHanging = false
  backend.isSubagentsHanging = false
  backend.hasHostAccess = true
  backend.isConfigFailing = false
  backend.configFailure = 502
  backend.isConfigHanging = false
})

const keysOf = (nodes: SessionNode[]): unknown[] => nodes.map((node) => (node.forks.length > 0 ? [node.row.key, keysOf(node.forks)] : node.row.key))

describe("sessionRows", () => {
  it("lists threads newest first and nests forks under their parent, orphans as roots", () => {
    const rows = sessionRows([
      thread("parent", "2026-01-02T00:00:00Z"),
      thread("fork", "2026-01-04T00:00:00Z", { parentThreadId: "parent" }),
      thread("orphan", "2026-01-01T00:00:00Z", { parentThreadId: "gone" }),
      thread("other", "2026-01-03T00:00:00Z"),
    ])
    expect(rows.map((row) => row.key)).toEqual(["fork", "other", "parent", "orphan"])
    expect(keysOf(sessionForest(rows))).toEqual(["other", ["parent", ["fork"]], "orphan"])
  })
})

describe("live lists", () => {
  // The backend refuses that socket without host access: opening it left the whole app "Reconnecting" for good.
  it.each([
    [true, 1],
    [false, 0],
  ])("opens the thread socket only once a config read after a failed one grants it: host access %s", async (hasHostAccess, sockets) => {
    backend.hasHostAccess = hasHostAccess
    backend.isConfigFailing = true
    const { unmount } = renderHook(() => useSessionRows())
    await expect(act(() => backendConfigResource.load())).rejects.toThrow()
    expect(FakeSocket.instances).toHaveLength(0)
    backend.isConfigFailing = false
    await act(() => backendConfigResource.load())
    expect(FakeSocket.instances).toHaveLength(sockets)
    unmount()
    await act(() => new Promise((resolve) => setTimeout(resolve, 2_100))) // the socket's idle close
  })

  it("leaves the config read to its owner, whose abort then ends it", async () => {
    const { unmount } = renderHook(() => useSessionRows())
    await act(() => new Promise((resolve) => setTimeout(resolve, 20)))
    expect(backend.queries.filter((query) => query.endsWith("/config"))).toEqual([])
    unmount()
  })
})

describe("loadBackendConfigAtStart", () => {
  afterEach(() => { vi.useRealTimers() })

  it("reads again after a failure and after a hung request, until the config is read", async () => {
    vi.useFakeTimers()
    const reads = () => backend.queries.filter((query) => query.endsWith("/config")).length
    backend.isConfigFailing = true
    const stop = loadBackendConfigAtStart()
    await vi.advanceTimersByTimeAsync(100)
    expect(reads()).toBe(1)
    backend.isConfigFailing = false
    backend.isConfigHanging = true
    await vi.advanceTimersByTimeAsync(2_000)
    expect(reads()).toBe(2)
    backend.isConfigHanging = false
    await vi.advanceTimersByTimeAsync(17_100)
    expect(reads()).toBe(3)
    expect(backendConfigResource.get()?.host_access).toBe(true)
    await vi.advanceTimersByTimeAsync(60_000)
    expect(reads()).toBe(3)
    stop()
  })

  it.each([401, 403])("does not ask again after a refusal (%s)", async (status) => {
    vi.useFakeTimers()
    Object.assign(backend, { isConfigFailing: true, configFailure: status })
    const stop = loadBackendConfigAtStart()
    await vi.advanceTimersByTimeAsync(60_000)
    expect(backend.queries.filter((query) => query.endsWith("/config"))).toHaveLength(1)
    stop()
  })
})

describe("threadOfSession", () => {
  it("resolves a listed thread by its id or its imported file's session id, else none, without any import request", async () => {
    const imported = thread("t-imported", "2026-01-02T00:00:00Z", {
      imported: { source: "omp", path: "/home/u/.omp/agent/sessions/-git/2026-01-01T00-00-00-000Z_0199-abc.jsonl", continuable: true },
    })
    backend.threads = [thread("listed", "2026-01-01T00:00:00Z"), imported]

    expect((await threadOfSession("listed"))?.threadId).toBe("listed")
    expect((await threadOfSession("0199-abc"))?.threadId).toBe("t-imported")
    expect(await threadOfSession("factory-agent-session")).toBeNull()
    expect(new Set(backend.queries)).toEqual(new Set(["/api/threads"]))
  })
})

describe("useSessionRows", () => {
  it("reads every thread, newest first", async () => {
    backend.threads = [thread("older", "2026-01-01T00:00:00Z"), thread("newer", "2026-01-02T00:00:00Z", { archived: true, cwd: "/work/other" })]
    const { result } = renderHook(() => useSessionRows())
    await waitFor(() => expect(result.current.rows.map((row) => row.key)).toEqual(["newer", "older"]))
    expect(backend.queries).toEqual(["/api/threads"])
  })
})

describe("useSessionStatuses", () => {
  afterEach(() => { vi.useRealTimers() })

  it("reads once per interval for all mounted lists, and goes on while one is left", async () => {
    vi.useFakeTimers()
    const reads = () => backend.queries.filter((query) => query === "/api/threads/subagents").length
    const first = renderHook(() => useSessionStatuses([]))
    await act(() => vi.advanceTimersByTimeAsync(5_000))
    const second = renderHook(() => useSessionStatuses([]))
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(reads()).toBe(2)

    await act(() => vi.advanceTimersByTimeAsync(60_000))
    expect(reads()).toBe(2 + 6)
    first.unmount()
    await act(() => vi.advanceTimersByTimeAsync(60_000))
    expect(reads()).toBe(2 + 12)
    second.unmount()
    await act(() => vi.advanceTimersByTimeAsync(60_000))
    expect(reads()).toBe(2 + 12)
  })

  it("replaces a read that hangs on a dead connection", async () => {
    vi.useFakeTimers()
    const reads = () => backend.queries.filter((query) => query === "/api/threads/subagents").length
    backend.isSubagentsHanging = true
    const { unmount } = renderHook(() => useSessionStatuses([]))
    await act(() => vi.advanceTimersByTimeAsync(10_000))
    expect(reads()).toBe(1)
    backend.isSubagentsHanging = false
    await act(() => vi.advanceTimersByTimeAsync(10_000))
    expect(reads()).toBe(2)
    unmount()
  })
})

describe("archiveSessionRow and deleteSessionRow", () => {
  it("show their result in the list of every session while its re-read still runs", async () => {
    backend.threads = [thread("archived", "2026-01-02T00:00:00Z"), thread("deleted", "2026-01-01T00:00:00Z")]
    const { result } = renderHook(() => useSessionRows())
    await waitFor(() => expect(result.current.rows).toHaveLength(2))
    const [archivedRow, deletedRow] = result.current.rows
    const listed = () => result.current.rows.map(({ key, thread: { archived } }) => ({ key, archived }))
    backend.isListHanging = true

    await act(async () => { await archiveSessionRow(archivedRow!, true) })
    expect(listed()).toEqual([{ key: "archived", archived: true }, { key: "deleted", archived: false }])
    await act(async () => { await deleteSessionRow(deletedRow!) })
    expect(listed()).toEqual([{ key: "archived", archived: true }])
    await act(async () => { await archiveSessionRow(archivedRow!, false) })
    expect(listed()).toEqual([{ key: "archived", archived: false }])
  })
})

describe("session states", () => {
  const calm = { running: false, waiting: false, unread: false }
  const warm = { ...calm, cachedUntil: Date.now() + 60 * 60_000 }
  const byUrgency = [
    ["needsYou", "Waits for your answer", { ...calm, waiting: true }],
    ["needsYou", "Failed", { ...calm, failed: true }],
    ["needsYou", "Merge failed", { ...calm, mergeFailure: "The gates failed" }],
    ["done", "Done, unread, cache warm", { ...warm, unread: true }],
    ["done", "Done, unread", { ...calm, unread: true }],
    ["merging", "Reviewing", { ...calm, workspaceJob: "Reviewing" }],
    ["merging", "Merging", { ...calm, workspaceJob: "Merging" }],
    ["merging", "Merging waves", { ...calm, factoryWork: { building: false, merging: true } }],
    ["merging", "Running and merging", { ...calm, factoryWork: { building: true, merging: true } }],
    ["working", "Running", { ...calm, running: true }],
    ["working", "Running waves", { ...calm, factoryWork: { building: true, merging: false } }],
    ["working", "Running subagents", { ...calm, hasSubagents: true }],
    ["pending", "Merge scheduled", { ...calm, workspaceJob: "Merge scheduled" }],
  ] satisfies [SessionState, string, Parameters<typeof sessionStatusMark>[0]][]

  it.each(byUrgency)("shows %s for %s", (state, label, status) => {
    expect(sessionStatusMark(status)).toEqual({ state, label })
  })

  it("shows what is done and read as done only while its cache is warm", () => {
    expect(sessionStatusMark(warm)).toEqual({ state: "done", label: "Done, cache warm" })
    expect(sessionStatusMark(calm)).toBeNull()
  })

  it("marks a group by its most pressing session, whatever their order, and not by what is done and read", () => {
    const statuses = byUrgency.map(([, , status]) => status)
    const shown = statuses.map((_, index) => sessionGroupMark([calm, ...statuses.slice(index).reverse()])?.label)
    expect(shown).toEqual(byUrgency.map(([, label]) => label))
    expect(sessionGroupMark([calm, warm])).toBeNull()
  })
})

describe("unread marks", () => {
  it("marks a thread unread once it changed since it was read, never while it runs, and clears on read", async () => {
    const readAt = "2026-01-01T00:00:00Z"
    backend.threads = [thread("watched", "2026-01-01T00:00:00Z", { readAt })]
    const { result, rerender } = renderHook(() => {
      const rows = useSessionRows()
      return { rows, status: useSessionStatuses(rows.rows).get("watched") }
    })
    await waitFor(() => expect(result.current.rows.rows).toHaveLength(1))
    expect(result.current.status?.unread).toBe(false)

    backend.threads = [thread("watched", "2026-01-01T00:05:00Z", { status: "running", readAt })]
    act(() => window.dispatchEvent(new Event("focus")))
    await waitFor(() => expect(result.current.status?.running).toBe(true))
    expect(result.current.status?.unread).toBe(false)

    backend.threads = [thread("watched", "2026-01-01T00:10:00Z", { readAt })]
    act(() => window.dispatchEvent(new Event("focus")))
    await waitFor(() => expect(result.current.status?.unread).toBe(true))

    act(() => markThreadRead("watched"))
    rerender()
    expect(result.current.status?.unread).toBe(false)
  })
})
