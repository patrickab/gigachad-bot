// The diff review's thread target against a fake backend: which threads are candidates, and delivery as one message
// straight to the chosen thread (steering it while it runs).
import { act, renderHook, waitFor } from "@testing-library/react"
import { beforeAll, describe, expect, it, vi } from "vitest"
import type { ThreadSummary } from "@/lib/domain/threads"
import { useThreadReviewTarget } from "../useThreadReviewTarget"

/** A socket that never opens: the thread list is read over HTTP only. */
class SilentSocket {
  static OPEN = 1
  readyState = 0
  onopen = null
  onmessage = null
  onclose = null
  send() {}
  close() {}
}

function thread(threadId: string, cwd: string, createdAt: string): ThreadSummary {
  return {
    threadId, title: threadId, cwd, harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt, updatedAt: createdAt, status: "idle", archived: false, pinned: false, parentThreadId: null, imported: null,
  }
}

const THREADS: ThreadSummary[] = [
  thread("older-in-folder", "/work/repo", "2026-01-01T00:00:00Z"),
  { ...thread("newest-below", "/work/repo/packages/app", "2026-03-01T00:00:00Z"), status: "running" },
  thread("middle-in-folder", "/work/repo/", "2026-02-01T00:00:00Z"),
  thread("sibling-prefix", "/work/repo-other", "2026-04-01T00:00:00Z"),
  thread("parent", "/work", "2026-05-01T00:00:00Z"),
]

/** Every message the backend received, per thread. */
const sentMessages: { threadId: string; text: string; mode: string }[] = []

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const path = new URL(String(input), "http://localhost").pathname
  const [, sentThreadId] = path.match(/\/threads\/([^/]+)\/send$/) ?? []
  if (sentThreadId) {
    const { text, mode } = JSON.parse(String(init?.body)) as { text: string; mode: string }
    sentMessages.push({ threadId: sentThreadId, text, mode })
    return new Response(null, { status: 204 })
  }
  if (!path.endsWith("/threads")) throw new Error(`Unexpected request ${path}`)
  return new Response(JSON.stringify(THREADS), { status: 200, headers: { "Content-Type": "application/json" } })
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", SilentSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

async function loadedTarget(folder: string) {
  const hook = renderHook(() => useThreadReviewTarget(folder))
  await waitFor(() => expect(vi.mocked(fetch)).toHaveBeenCalled())
  return hook
}

describe("useThreadReviewTarget", () => {
  it("offers the threads in the folder or below it, newest first and preselected", async () => {
    const { result } = await loadedTarget("/work/repo")
    await waitFor(() => expect(result.current).toBeDefined())
    const choice = result.current!.choice
    expect(choice.options.map((option) => option.id)).toEqual(["newest-below", "middle-in-folder", "older-in-folder"])
    expect(choice.chosen).toBe("newest-below")
  })

  it("has no target when no thread works in the folder", async () => {
    const { result } = renderHook(() => ({ loaded: useThreadReviewTarget("/work/repo"), elsewhere: useThreadReviewTarget("/elsewhere") }))
    await waitFor(() => expect(result.current.loaded).toBeDefined())
    expect(result.current.elsewhere).toBeUndefined()
  })

  it("sends the review once to the chosen thread, as a prompt while idle and a steer while running", async () => {
    const { result } = await loadedTarget("/work/repo")
    await waitFor(() => expect(result.current).toBeDefined())
    act(() => result.current!.choice.choose("older-in-folder"))
    expect(result.current!.choice.chosen).toBe("older-in-folder")

    await act(() => result.current!.send("Review of the diff"))
    act(() => result.current!.choice.choose("newest-below"))
    await act(() => result.current!.send("Second review"))

    expect(sentMessages).toEqual([
      { threadId: "older-in-folder", text: "Review of the diff", mode: "prompt" },
      { threadId: "newest-below", text: "Second review", mode: "steer" },
    ])
  })
})
