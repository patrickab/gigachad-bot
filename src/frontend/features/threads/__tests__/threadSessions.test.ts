// The Pi session lists' rows against a fake backend: threads per cwd, forks under their parent, and unread marks that follow
// the thread's `updatedAt`.
import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { ThreadSummary } from "@/lib/domain/threads"
import { markThreadRead, resetResources, sessionForest, sessionRows, type SessionNode } from "@/lib/client"
import { useSessionRows, useThreadSessionStatus } from "../threadSessions"

/** A socket that never opens: the lists are read over HTTP only. */
class SilentSocket {
  static OPEN = 1
  readyState = 0
  onopen = null
  onmessage = null
  onclose = null
  send() {}
  close() {}
}

function thread(threadId: string, updatedAt: string, extra: Partial<ThreadSummary> = {}): ThreadSummary {
  return {
    threadId, title: threadId, cwd: "/work/repo", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: updatedAt, updatedAt, status: "idle", archived: false, pinned: false, parentThreadId: null, imported: null, ...extra,
  }
}

const backend = { threads: [] as ThreadSummary[], queries: [] as string[] }

function json(value: unknown): Response {
  return new Response(JSON.stringify(value), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL): Promise<Response> {
  const url = new URL(String(input), "http://localhost")
  backend.queries.push(`${url.pathname}${url.search}`)
  if (url.pathname.endsWith("/threads")) return json(backend.threads)
  throw new Error(`Unexpected request ${url.pathname}`)
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", SilentSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

afterEach(() => {
  resetResources()
  backend.threads = []
  backend.queries = []
})

const keysOf = (nodes: SessionNode[]): unknown[] => nodes.map((node) => (node.forks.length > 0 ? [node.row.key, keysOf(node.forks)] : node.row.key))

describe("sessionRows", () => {
  it("lists threads newest first and nests forks under their parent, orphans as roots", () => {
    const rows = sessionRows([
      thread("parent", "2026-01-02T00:00:00Z"),
      thread("fork", "2026-01-04T00:00:00Z", { parentThreadId: "parent" }),
      thread("orphan", "2026-01-01T00:00:00Z", { parentThreadId: "gone" }),
    ])
    expect(rows.map((row) => row.key)).toEqual(["fork", "parent", "orphan"])
    expect(keysOf(sessionForest(rows))).toEqual([["parent", ["fork"]], "orphan"])
  })
})

describe("useSessionRows", () => {
  it("reads the threads of the asked cwd", async () => {
    backend.threads = [thread("in-cwd", "2026-01-02T00:00:00Z")]
    const { result } = renderHook(() => useSessionRows({ cwd: "/work/repo" }))
    await waitFor(() => expect(result.current.rows.map((row) => row.key)).toEqual(["in-cwd"]))
    expect(backend.queries).toEqual(expect.arrayContaining(["/api/threads?cwd=%2Fwork%2Frepo"]))
  })
})

describe("unread marks", () => {
  it("counts a thread first seen as read, marks it unread once its updatedAt moves on, and clears on read", async () => {
    backend.threads = [thread("watched", "2026-01-01T00:00:00Z")]
    const { result, rerender } = renderHook(() => ({ rows: useSessionRows(), status: useThreadSessionStatus("watched") }))
    await waitFor(() => expect(result.current.rows.rows).toHaveLength(1))
    expect(result.current.status.unread).toBe(false)

    backend.threads = [thread("watched", "2026-01-01T00:05:00Z", { status: "running" })]
    act(() => window.dispatchEvent(new Event("focus")))
    await waitFor(() => expect(result.current.status.running).toBe(true))
    expect(result.current.status.unread).toBe(false)

    backend.threads = [thread("watched", "2026-01-01T00:10:00Z")]
    act(() => window.dispatchEvent(new Event("focus")))
    await waitFor(() => expect(result.current.status.unread).toBe(true))

    act(() => markThreadRead("watched"))
    rerender()
    expect(result.current.status.unread).toBe(false)
  })
})
