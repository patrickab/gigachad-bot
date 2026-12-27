// Held follow-ups against a fake backend: sent as `prompt` one per ended turn in order, never while the thread runs,
// and `takeBack` hands back the unsent ones, text and images, so none goes out afterwards.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import type { OutgoingImage, TakenBackMessage } from "@/lib/client"
import type { EngineEvent, ThreadSummary } from "@/lib/domain/threads"
import { compactAfterTurn, useFailedCompaction, useThreadFollowUps } from "../useThreadFollowUps"

/** An engine event without the fields the fake socket fills in. */
type EventBody = EngineEvent extends infer Event ? (Event extends unknown ? Omit<Event, "cursor" | "session" | "at"> : never) : never

const at = "2026-01-01T00:00:00Z"
let cursor = 0

/** The backend's end of the page's socket. */
class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  readyState = 0
  onopen: (() => void) | null = null
  onmessage: ((message: { data: string }) => void) | null = null
  onclose: ((event: { reason: string }) => void) | null = null

  constructor() {
    FakeSocket.instances.push(this)
  }

  send(data: string) {
    const { type, threadId, cursor } = JSON.parse(data)
    const answer = { type: "subscribed", threadId, resumed: cursor !== undefined }
    if (type === "subscribe") act(() => this.onmessage?.({ data: JSON.stringify(answer) }))
  }

  close() {}

  open() {
    this.readyState = FakeSocket.OPEN
    act(() => this.onopen?.())
  }

  emit(threadId: string, event: EventBody) {
    cursor += 1
    const frame = { type: "event", threadId, event: { ...event, cursor: `c${cursor}`, session: threadId, at } }
    act(() => this.onmessage?.({ data: JSON.stringify(frame) }))
  }
}

function runningSummary(threadId: string): ThreadSummary {
  return {
    threadId, title: null, cwd: "/w", harness: "pi", model: { harness: "pi", model: "m", thinking: null }, role: null,
    createdAt: at, updatedAt: at, status: "running", archived: false, pinned: false, isReadOnly: false, parentThreadId: null, imported: null,
  }
}

/** How `/send` fails: engine still to be replaced, genai-host away, genai-host's answer lost after the message arrived, refused for good. */
type SendFailure = "outdated" | "unreachable" | "answer lost" | "refused"
let sendFailure: SendFailure | null = null

/** The user messages `/items` answers, per thread; null: the read fails. */
let userTexts: Record<string, string[]> | null = {}

/** A user message before the newest page, which only a read of the whole thread answers. */
let unloadedText: string | null = null

/** The bodies posted to `/send`, per thread. */
const sent: { threadId: string; text: string; mode: string }[] = []

/** The bodies posted to `/command`, per thread. */
const commands: { threadId: string; name: string; args: string }[] = []
let isCommandRefused = false

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } })
}

function refusal(status: number, detail: unknown): Response {
  return new Response(JSON.stringify({ detail }), { status, headers: { "Content-Type": "application/json" } })
}

async function fakeFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const { pathname: path, searchParams } = new URL(input instanceof Request ? input.url : String(input))
  const [, threadId, rest = ""] = path.match(/\/threads\/([^/]+)(\/[a-z-]+)?$/) ?? []
  switch (rest) {
    case "":
      return jsonResponse(runningSummary(threadId))
    case "/items":
      if (userTexts === null) return refusal(503, "genai-host is not reachable")
      return jsonResponse({
        items: [
          ...(unloadedText !== null && searchParams.has("whole") ? [{ id: "old", text: unloadedText }] : []),
          ...(userTexts[threadId] ?? []).map((text, index) => ({ id: `u${index}`, text })),
        ].map(({ id, text }) => ({ id, turn: `t-${id}`, at, type: "user", content: [{ type: "text", text }] })),
        earlier: unloadedText !== null && !searchParams.has("whole") ? { before: "u0", toolNames: {} } : null,
      })
    case "/checkpoints":
      return jsonResponse([])
    case "/ui-parts":
      return jsonResponse({ parts: [] })
    case "/pending":
      return jsonResponse([])
    case "/tool-status":
      return jsonResponse({ lines: [] })
    case "/command": {
      if (isCommandRefused) return refusal(409, "The workspace ended")
      commands.push({ threadId, ...JSON.parse(String(init?.body)) })
      return new Response(null, { status: 204 })
    }
    case "/send": {
      const { text, mode } = JSON.parse(String(init?.body))
      if (sendFailure === "outdated") return refusal(503, { code: "engine_outdated", message: "The engine must be updated first" })
      if (sendFailure === "refused") return refusal(409, "The workspace ended")
      if (sendFailure === "answer lost") userTexts = { [threadId]: [`A note first\n\n${text}`] }
      if (sendFailure !== null) return refusal(503, "genai-host is not reachable")
      sent.push({ threadId, text, mode })
      return new Response(null, { status: 204 })
    }
  }
  throw new Error(`Unexpected request ${path}`)
}

function socket(): FakeSocket {
  const current = FakeSocket.instances.at(-1)!
  if (current.readyState !== FakeSocket.OPEN) current.open()
  return current
}

function endTurn(threadId: string, turn: string) {
  socket().emit(threadId, { type: "turn.ended", turn, result: { status: "completed", usage: null } })
}

function startTurn(threadId: string, turn: string) {
  socket().emit(threadId, { type: "turn.started", turn })
}

/** Let the fake fetches and the store updates they cause settle. */
async function settle() {
  await act(() => new Promise((resolve) => setTimeout(resolve, 20)))
}

function textsSentTo(threadId: string): string[] {
  return sent.filter((body) => body.threadId === threadId).map((body) => body.text)
}

const unmounts: (() => void)[] = []

function mountFollowUps(threadId: string) {
  const { result, unmount } = renderHook(() => useThreadFollowUps(threadId))
  unmounts.push(unmount)
  return result
}

/** Hold a message as a view does: by a send the outdated engine refuses. */
async function sendRefused(followUps: ReturnType<typeof mountFollowUps>, text: string, images: OutgoingImage[] = []) {
  sendFailure = "outdated"
  await act(() => followUps.current.send(text, images, "followUp"))
  sendFailure = null
}

beforeAll(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  vi.stubGlobal("fetch", vi.fn(fakeFetch))
})

afterEach(() => {
  unmounts.splice(0).forEach((unmount) => unmount())
  sent.length = 0
  commands.length = 0
  isCommandRefused = false
  sendFailure = null
  userTexts = {}
  vi.useRealTimers()
})

describe("useThreadFollowUps", () => {
  it("sends nothing while the thread runs, then one held text per ended turn, in order, as prompt", async () => {
    const followUps = mountFollowUps("order")
    await sendRefused(followUps, "first")
    await sendRefused(followUps, "second")
    socket()
    await settle()
    expect(sent).toEqual([])
    expect(followUps.current.texts).toEqual(["first", "second"])

    endTurn("order", "t1")
    await settle()
    expect(sent).toEqual([{ threadId: "order", text: "first", mode: "prompt" }])
    expect(followUps.current.texts).toEqual(["second"])

    startTurn("order", "t2")
    await settle()
    expect(textsSentTo("order")).toEqual(["first"])

    endTurn("order", "t2")
    await settle()
    expect(textsSentTo("order")).toEqual(["first", "second"])
    expect(followUps.current.texts).toEqual([])
  })

  it("sends a follow-up held after the thread was let go and held again, once its turn ends", async () => {
    const firstView = mountFollowUps("again")
    await sendRefused(firstView, "A")
    socket()
    await settle()
    endTurn("again", "t1")
    await settle()
    expect(textsSentTo("again")).toEqual(["A"])
    unmounts.splice(0).forEach((unmount) => unmount())

    const secondView = mountFollowUps("again")
    await sendRefused(secondView, "C")
    await settle()
    expect(textsSentTo("again")).toEqual(["A"])
    endTurn("again", "t2")
    await settle()
    expect(textsSentTo("again")).toEqual(["A", "C"])
  })

  it("sends a message at once when none waits, and hands any other failure to the caller", async () => {
    const followUps = mountFollowUps("direct")
    await act(() => followUps.current.send("now", [], "steer"))
    expect(sent).toEqual([{ threadId: "direct", text: "now", mode: "steer" }])

    sendFailure = "refused"
    await expect(followUps.current.send("never", [], "steer")).rejects.toThrow("The workspace ended")
    expect(followUps.current.texts).toEqual([])
  })

  it("holds a message the outdated engine refused, and queues the next one behind it", async () => {
    const followUps = mountFollowUps("behind")
    sendFailure = "outdated"
    await act(() => followUps.current.send("first", [], "steer"))
    socket()
    await settle()
    endTurn("behind", "t1")
    await settle()
    expect(followUps.current.waiting).not.toBeNull()

    sendFailure = null
    await act(() => followUps.current.send("second", [], "steer"))
    expect(followUps.current.texts).toEqual(["first", "second"])
    expect(textsSentTo("behind")).toEqual([])
  })

  /** A follow-up "go on" whose first send, at the turn's end, fails with `failure`; timers are fake from then on. */
  async function mountFailed(threadId: string, failure: SendFailure) {
    const followUps = mountFollowUps(threadId)
    await sendRefused(followUps, "go on")
    socket()
    await settle()
    vi.useFakeTimers()
    sendFailure = failure
    endTurn(threadId, "t1")
    await pass(20)
    return followUps
  }

  const pass = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))

  it("repeats a send the outdated engine refused until it goes out, also when genai-host is away meanwhile", async () => {
    const followUps = await mountFailed("outdated", "outdated")
    const outdated = "The engine must be updated first. Your message is sent again automatically."
    expect(followUps.current).toMatchObject({ texts: ["go on"], waiting: outdated })

    sendFailure = "unreachable"
    userTexts = null
    await pass(10_000)
    const unreachable = "genai-host is not reachable. Your message is sent again automatically."
    expect(followUps.current).toMatchObject({ texts: ["go on"], waiting: unreachable, isSending: false })

    sendFailure = null
    await pass(10_000)
    expect(textsSentTo("outdated")).toEqual([]) // not before the thread's items can be read
    expect(followUps.current.texts).toEqual(["go on"])

    userTexts = {}
    await pass(10_000)
    expect(textsSentTo("outdated")).toEqual(["go on"])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("does not repeat a send that arrived although its answer was lost", async () => {
    const followUps = await mountFailed("lost", "answer lost")
    expect(followUps.current.texts).toEqual(["go on"])

    sendFailure = null
    await pass(20_000)
    expect(textsSentTo("lost")).toEqual([])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("sends a held text again although an older message that is not loaded contains it", async () => {
    userTexts = { long: ["hello"] }
    unloadedText = "go on with the plan"
    const followUps = await mountFailed("long", "unreachable")

    sendFailure = null
    await pass(20_000)
    expect(textsSentTo("long")).toEqual(["go on"])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("keeps a text refused for good, with the reason, until it is taken back", async () => {
    const followUps = await mountFailed("refused", "refused")
    sendFailure = null
    await pass(30_000)
    expect(textsSentTo("refused")).toEqual([])
    expect(followUps.current).toMatchObject({ texts: ["go on"], waiting: "The workspace ended. Your message was not sent." })

    let takenBack: TakenBackMessage[] = []
    act(() => {
      takenBack = followUps.current.takeBack()
    })
    expect(takenBack).toEqual([{ text: "go on", images: [] }])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("hands back text and images of every held message on takeBack and sends none of them afterwards", async () => {
    const screenshot = { mimeType: "image/png", data: btoa("frog") }
    const followUps = mountFollowUps("back")
    await sendRefused(followUps, "one", [screenshot])
    await sendRefused(followUps, "two")
    socket()
    await settle()

    let takenBack: TakenBackMessage[] = []
    act(() => {
      takenBack = followUps.current.takeBack()
    })
    expect(takenBack).toEqual([{ text: "one", images: [screenshot] }, { text: "two", images: [] }])
    expect(followUps.current.texts).toEqual([])

    endTurn("back", "t1")
    await settle()
    expect(textsSentTo("back")).toEqual([])
  })
})

describe("compactAfterTurn", () => {
  it("compacts once when the turn ends, although the view that asked is gone, and not again for the next view", async () => {
    mountFollowUps("compact")
    socket()
    startTurn("compact", "t1")
    await settle()
    act(() => compactAfterTurn("compact", "replaced"))
    act(() => compactAfterTurn("compact", "keep code"))
    unmounts.splice(0).forEach((unmount) => unmount())
    await settle()
    expect(commands).toEqual([])

    endTurn("compact", "t1")
    await settle()
    expect(commands).toEqual([{ threadId: "compact", name: "compact", args: "keep code" }])

    mountFollowUps("compact")
    startTurn("compact", "t2")
    endTurn("compact", "t2")
    await settle()
    expect(commands).toHaveLength(1)
  })

  it("keeps a failure for the thread's next view until it is forgotten", async () => {
    mountFollowUps("compact-fails")
    socket()
    startTurn("compact-fails", "t1")
    await settle()
    act(() => compactAfterTurn("compact-fails", ""))
    unmounts.splice(0).forEach((unmount) => unmount())
    isCommandRefused = true
    endTurn("compact-fails", "t1")
    await settle()

    const { result, unmount } = renderHook(() => useFailedCompaction("compact-fails"))
    unmounts.push(unmount)
    expect(result.current[0]).toMatchObject({ message: "The workspace ended" })
    act(() => result.current[1]())
    expect(result.current[0]).toBeUndefined()
  })
})
