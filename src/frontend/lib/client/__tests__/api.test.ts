// @vitest-environment node
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest"

import * as api from "../api"

type Call = { url: string; init: RequestInit }

function fetchRecorder(calls: Call[]) {
  return vi.fn(async (input: URL | RequestInfo, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString()
    calls.push({ url, init: init ?? {} })
    return new Response(JSON.stringify({ ok: true }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    })
  })
}

function lastCall(calls: Call[]): Call {
  return calls[calls.length - 1]
}

beforeEach(() => {
  vi.stubGlobal("fetch", fetchRecorder([]))
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe("api.ts — fileForm helper", () => {
  it("uploads use multipart FormData with the file under 'file'", async () => {
    const calls: Call[] = []
    vi.stubGlobal("fetch", fetchRecorder(calls))

    await api.uploadFile("chat-1", new File(["%PDF"], "x.pdf"))

    const { url, init } = lastCall(calls)
    expect(url).toContain("/files/upload?chat_id=chat-1")
    expect(init.method).toBe("POST")
    expect(init.body).toBeInstanceOf(FormData)
    const form = init.body as FormData
    expect(form.get("file")).toBeInstanceOf(File)
    expect((form.get("file") as File).name).toBe("x.pdf")
    // The browser sets it, with the boundary
    expect(new Headers(init.headers).get("Content-Type")).toBeNull()
    // A hung backend must not hang the upload forever
    expect(init.signal).toBeInstanceOf(AbortSignal)
  })

})

describe("api.ts — pastePiVideo", () => {
  it.each([
    ["by its absolute path, so a session in another folder finds it", "/git/shop", "/git/shop/.pi/pastes/clip.mp4"],
    ["relative where a space would end the mention early", "/git/my shop", ".pi/pastes/clip.mp4"],
  ])("names the stored video %s", async (_, folder, mentioned) => {
    const stored = { path: `${folder}/.pi/pastes/clip.mp4`, mention: ".pi/pastes/clip.mp4" }
    vi.stubGlobal("fetch", vi.fn(async () => Response.json(stored)))

    await expect(api.pastePiVideo(new File(["frog"], "clip.mp4"), { cwd: folder })).resolves.toBe(mentioned)
  })
})

describe("the zettelkasten's relayed refusals", () => {
  it.each([
    ["an edit", () => api.editZettelkastenNote("raft", "new", "old")],
    ["a read", () => api.zettelkastenNote("raft")],
    ["a new folder", () => api.createZettelkastenFolder("sync")],
  ])("reject %s with genai-host's message and code", async (_, call) => {
    const refusal = { code: "conflict", message: "The note raft was changed meanwhile." }
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(refusal), { status: 409, headers: { "Content-Type": "application/json" } })))
    await expect(call()).rejects.toMatchObject({ message: refusal.message, status: 409, code: "conflict" })
  })
})

describe("api.ts — ensureOk surfaces FastAPI detail on error", () => {
  it("throws the detail message from a 4xx response", async () => {
    vi.mocked(fetch).mockResolvedValue(
      new Response(JSON.stringify({ detail: "boom" }), { status: 400 }),
    )

    await expect(api.deletePrompt("s")).rejects.toThrow("boom")
  })
})

describe("api.ts — callFactory", () => {
  it("fails with the core's message, code and detail of a refusal", async () => {
    const refusal = { code: "refused", message: "task abc has 1 unmerged commit", detail: { force: true } }
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail: refusal }), { status: 409 })))

    await expect(api.callFactory("tasks.remove", { id: "abc" })).rejects.toMatchObject({ name: "ApiError", status: 409, ...refusal })
  })
})

describe("api.ts — saveChat", () => {
  it("saves a chat of the open project through its project tab", async () => {
    const calls: Call[] = []
    vi.stubGlobal("fetch", fetchRecorder(calls))

    await api.saveChat("proj/notes.json", "proj", [], { chatId: "c", title: "notes" })

    const { url, init } = lastCall(calls)
    expect(url).toContain("/projects/proj/tabs/notes.json")
    expect(JSON.parse(init.body as string)).toMatchObject({ title: "notes" })
  })

  it("saves any other chat as a plain history without a tab name", async () => {
    const calls: Call[] = []
    vi.stubGlobal("fetch", fetchRecorder(calls))

    await api.saveChat("other/notes.json", "proj", [], { chatId: "c", title: "notes" })

    const { url, init } = lastCall(calls)
    expect(url).toContain("/chat-histories/other/notes.json")
    expect(JSON.parse(init.body as string)).not.toHaveProperty("tab_name")
  })
})

describe("api.ts — gzip of JSON bodies", () => {
  it("sends a large body gzipped, with its content unchanged", async () => {
    const calls: Call[] = []
    vi.stubGlobal("fetch", fetchRecorder(calls))
    const content = "Grüße 🐸 ".repeat(10_000)
    await api.saveChatHistory("chat.json", [{ role: "user", content }], {})

    const { body, headers } = lastCall(calls).init
    expect(new Headers(headers).get("Content-Encoding")).toBe("gzip")
    expect(new Headers(headers).get("Content-Type")).toBe("application/json")
    const inflated = new Blob([body as ArrayBuffer]).stream().pipeThrough(new DecompressionStream("gzip"))
    expect((await new Response(inflated).json()).messages).toEqual([{ role: "user", content }])
  })
})

describe("api.ts — an unreachable backend (hot reload, restart)", () => {
  const ok = () => new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } })

  beforeEach(() => { vi.useFakeTimers() })
  afterEach(() => { vi.useRealTimers() })

  it("retries an idempotent request until the backend answers", async () => {
    const fetch = vi.fn().mockRejectedValueOnce(new TypeError("Failed to fetch")).mockRejectedValueOnce(new TypeError("Failed to fetch")).mockResolvedValueOnce(ok())
    vi.stubGlobal("fetch", fetch)
    const repositories = api.fetchPiRepositories()
    await vi.runAllTimersAsync()
    await expect(repositories).resolves.toEqual([])
    expect(fetch).toHaveBeenCalledTimes(3)
  })

  it("gives up once the retry window is over", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")))
    const repositories = api.fetchPiRepositories()
    const settled = expect(repositories).rejects.toThrow("Failed to fetch")
    await vi.runAllTimersAsync()
    await settled
  })

  it("sends a POST that is not safe to repeat only once", async () => {
    const fetch = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"))
    vi.stubGlobal("fetch", fetch)
    await expect(api.pastePiVideo(new File(["video"], "clip.mp4", { type: "video/mp4" }), { repo: "repo" })).rejects.toThrow("Failed to fetch")
    expect(fetch).toHaveBeenCalledTimes(1)
  })

  it("stops retrying when the caller aborts", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")))
    const controller = new AbortController()
    const settings = api.fetchPiPackages(controller.signal)
    const settled = expect(settings).rejects.toMatchObject({ name: "AbortError" })
    controller.abort()
    await vi.runAllTimersAsync()
    await settled
  })
})

describe("api.ts — canvas snapshots", () => {
  it("gives packed ink its points back and leaves plain points alone", async () => {
    const urls: string[] = []
    vi.stubGlobal("fetch", vi.fn(async (input: URL | RequestInfo) => {
      urls.push(input instanceof Request ? input.url : String(input))
      return new Response(JSON.stringify({
        revision: 3,
        document: { version: 1, frames: [], attachments: [], texts: [], strokes: [
          { id: "s", color: "#000", packedPoints: [1234, -560, 501, 1, 567, -1, 98765, 22, 500] },
          { id: "old", points: [[1.23456, 2, 0.5]] },
        ] },
      }), { status: 200, headers: { "Content-Type": "application/json" } })
    }))

    const { revision, document } = await api.loadCanvasSnapshot(api.canvasEndpoint("notes/a b.canvas"))

    expect(urls).toEqual([expect.stringContaining("/api/canvases/notes/a%20b.canvas?packed=true")])
    expect(revision).toBe(3)
    expect(document.strokes).toEqual([
      { id: "s", color: "#000", points: [[12.34, -5.6, 0.501], [12.35, 0.07, 0.5], [1000, 0.29, 1]] },
      { id: "old", points: [[1.23456, 2, 0.5]] },
    ])
  })
})

describe("api.ts — a running agent's session read again", () => {
  const text = (itemId: string) => ({ kind: "assistant" as const, itemId, text: itemId })
  const call = (itemId: string, result?: object) => ({ kind: "toolCall", itemId, name: "bash", args: {}, result }) as never

  it("asks for what follows the items that cannot change, and answers the whole transcript", async () => {
    const urls: string[] = []
    const following = [call("c1", { images: [] }), text("a2")]
    vi.stubGlobal("fetch", vi.fn(async (input: URL | RequestInfo) => {
      urls.push(input instanceof Request ? input.url : input.toString())
      return new Response(JSON.stringify({ items: following, complete: true, after: "a1" }), { headers: { "Content-Type": "application/json" } })
    }))

    const { items } = await api.fetchLegacySessionItems("s", [text("a1"), call("c1"), text("a2")])

    expect(urls).toEqual([expect.stringContaining("/api/threads/legacy/s/items?after=a1")])
    expect(items).toEqual([text("a1"), ...following])
  })

  it("takes the whole transcript when the held item is gone", async () => {
    vi.stubGlobal("fetch", vi.fn(async () =>
      new Response(JSON.stringify({ items: [text("b1")], complete: true, after: null }), { headers: { "Content-Type": "application/json" } })))

    expect((await api.fetchLegacySessionItems("s", [text("a1")])).items).toEqual([text("b1")])
  })
})
