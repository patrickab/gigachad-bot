import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, renderHook, waitFor } from "@testing-library/react"
import { useThreadSelector } from "@/features/threads/useThread"
import type { Checkpoint, TranscriptItem } from "@/lib/domain/threads"
import type { UserItem } from "../ThreadTranscript"
import { useThreadTurnActions } from "../useThreadTurnActions"
import { assistantItem, FakeSocket, socket, threadSummary, userItem } from "./fakeThreadBackend"

const AT = "2026-01-01T00:00:00Z"
const MODEL = { harness: "pi", model: "anthropic/claude", thinking: "high" }

const engine = { items: [] as TranscriptItem[], checkpoints: [] as Checkpoint[], requests: [] as { method: string; path: string; body: unknown }[] }

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const path = new URL(String(input)).pathname.replace(/^.*\/api/, "")
  const method = init?.method ?? "GET"
  const body = typeof init?.body === "string" ? JSON.parse(init.body) : null
  engine.requests.push({ method, path, body })
  if (method === "POST" && path === "/threads") return json(threadSummary("t-new", { cwd: body.cwd, model: body.model }))
  if (method === "POST") return new Response(null, { status: 204 })
  if (path === "/threads/t1") return json(threadSummary("t1", { cwd: "/w/repo", model: MODEL }))
  if (path === "/threads/t1/items") return json({ items: engine.items })
  if (path === "/threads/t1/checkpoints") return json(engine.checkpoints)
  if (path === "/threads/t1/ui-parts") return json({ parts: [] })
  if (path === "/threads/t1/images/img-1") return new Response("png-bytes", { headers: { "Content-Type": "image/png" } })
  return new Response(JSON.stringify({ detail: `unknown ${path}` }), { status: 404 })
}

const posts = () => engine.requests.filter((request) => request.method === "POST").map(({ path, body }) => ({ path, body }))

const IMAGE = { url: "http://localhost/api/threads/t1/images/img-1?mime=image%2Fpng", mimeType: "image/png" }
const SENT_IMAGE = { mimeType: "image/png", data: btoa("png-bytes") }

const prompt = (itemId: string, text: string): UserItem => ({ kind: "user", itemId, text, images: [IMAGE], contextLabels: [] })

/** The hook on thread `t1`, held live as `ThreadView` holds it, once its transcript is read. */
async function renderTurnActions(openThread: (threadId: string) => void) {
  const { result } = renderHook(() => {
    const isLoaded = useThreadSelector("t1", (state) => state.isLoaded)
    return { isLoaded, actions: useThreadTurnActions("t1", openThread) }
  })
  socket()
  await waitFor(() => expect(result.current.isLoaded).toBe(true))
  return result.current.actions
}

describe("useThreadTurnActions", () => {
  beforeEach(() => {
    engine.items = [userItem("u1", "turn-1", "first"), assistantItem("a1", "turn-1", "one"), userItem("u2", "turn-2", "second"), assistantItem("a2", "turn-2", "two")]
    engine.checkpoints = [{ id: "cp-1", turn: "turn-1", at: AT }, { id: "cp-2", turn: "turn-2", at: AT }]
    engine.requests.length = 0
    vi.stubGlobal("WebSocket", FakeSocket)
    vi.stubGlobal("fetch", vi.fn(fakeFetch))
  })
  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  it("rewinds to the checkpoint before the edited turn, restoring files, then sends the edited text and images", async () => {
    const actions = await renderTurnActions(vi.fn())

    await actions.onEdit!(prompt("u2", "second"), "second, edited")

    expect(posts()).toEqual([
      { path: "/threads/t1/rewind", body: { checkpointId: "cp-1", restoreFiles: true } },
      { path: "/threads/t1/send", body: { text: "second, edited", images: [SENT_IMAGE], mode: "prompt" } },
    ])
  })

  it("starts a new thread with the edited text when the edited prompt is before the first checkpoint", async () => {
    const openThread = vi.fn()
    const actions = await renderTurnActions(openThread)

    await actions.onEdit!(prompt("u1", "first"), "first, edited")

    expect(posts()).toEqual([
      { path: "/threads", body: { cwd: "/w/repo", model: MODEL } },
      { path: "/threads/t-new/send", body: { text: "first, edited", images: [SENT_IMAGE], mode: "prompt" } },
    ])
    expect(openThread).toHaveBeenCalledWith("t-new")
  })
})
