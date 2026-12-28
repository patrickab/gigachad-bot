// Held follow-ups against a fake backend: sent as `prompt` one per ended turn in order, never while the thread runs,
// each repeated with its own key after an attempt without an answer, and `takeBack` hands back the unsent ones, text and images, so none goes out afterwards.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { sendToThread, type OutgoingImage, type TakenBackMessage } from "@/lib/client"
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

/** Holds the answers to `/send` back until it resolves. */
let sendGate: Promise<void> | null = null

/** The turn each thread's engine runs, as the fake engine knows it. */
const runningThreads = new Set<string>()

/** The keys of the messages that arrived. */
const arrivedKeys = new Set<string>()

/** Every body posted to `/send`, also of attempts that failed. */
const attempts: { text: string; images: OutgoingImage[]; message_key?: string }[] = []

/** The messages that arrived, per thread. */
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
  const { pathname: path } = new URL(input instanceof Request ? input.url : String(input))
  const [, threadId, rest = ""] = path.match(/\/threads\/([^/]+)(\/[a-z-]+)?$/) ?? []
  switch (rest) {
    case "":
      return jsonResponse(runningSummary(threadId))
    case "/items":
      return jsonResponse({ items: [], earlier: null })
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
      const body = JSON.parse(String(init?.body))
      const { text, mode, message_key: key } = body
      attempts.push(body)
      if (sendGate) await sendGate
      if (sendFailure === "outdated") return refusal(503, { code: "engine_outdated", message: "The engine must be updated first" })
      if (sendFailure === "refused") return refusal(409, "The workspace ended")
      if (sendFailure === "unreachable") return refusal(503, "genai-host is not reachable")
      if (arrivedKeys.has(key)) return new Response(null, { status: 204 })
      if (key && runningThreads.has(threadId)) return refusal(409, "The thread is running")
      if (key) arrivedKeys.add(key)
      sent.push({ threadId, text, mode })
      if (sendFailure === "answer lost") return refusal(503, "genai-host is not reachable")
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
  runningThreads.delete(threadId)
  socket().emit(threadId, { type: "turn.ended", turn, result: { status: "completed", usage: null } })
}

function startTurn(threadId: string, turn: string) {
  runningThreads.add(threadId)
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

/** A message another view or device sends into the thread. */
async function sendFromElsewhere(threadId: string, text: string) {
  await sendToThread(threadId, text, [], "prompt")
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
  sendGate = null
  attempts.length = 0
  arrivedKeys.clear()
  runningThreads.clear()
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

  /** Held follow-ups whose first send, at the turn's end, fails with `failure`; timers are fake from then on. */
  async function mountFailed(threadId: string, failure: SendFailure, texts = ["go on"], images: OutgoingImage[] = []) {
    const followUps = mountFollowUps(threadId)
    for (const text of texts) await sendRefused(followUps, text, images)
    attempts.length = 0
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
    await pass(10_000)
    const unreachable = "genai-host is not reachable. Your message is sent again automatically."
    expect(followUps.current).toMatchObject({ texts: ["go on"], waiting: unreachable, isSending: false })

    sendFailure = null
    await pass(10_000)
    expect(textsSentTo("outdated")).toEqual(["go on"])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  const attemptedKeys = () => attempts.map((attempt) => attempt.message_key)

  it.each([
    ["a text", "lost-text", "go on", []],
    ["an images-only message", "lost-images", "", [{ mimeType: "image/png", data: btoa("frog") }]],
  ])("repeats %s that arrived without an answer with its key while its turn runs, and it leaves the list", async (_, threadId, text, images) => {
    const followUps = await mountFailed(threadId, "answer lost", [text], images)
    expect(followUps.current.texts).toEqual([text])

    startTurn(threadId, "t2")
    sendFailure = null
    await pass(10_000)
    const attempt = { text, images, mode: "prompt", message_key: expect.any(String) }
    expect(attempts).toEqual([attempt, attempt])
    expect(new Set(attemptedKeys()).size).toBe(1)
    expect(textsSentTo(threadId)).toEqual([text])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("sends a held text that did not arrive once the running turn ends, although that turn's message contains it", async () => {
    const followUps = await mountFailed("contained", "unreachable", ["ok"])
    sendFailure = null
    await act(() => sendFromElsewhere("contained", "ok, look again"))
    startTurn("contained", "t2")
    await pass(10_000)
    expect(textsSentTo("contained")).toEqual(["ok, look again"])
    expect(followUps.current.texts).toEqual(["ok"])

    endTurn("contained", "t2")
    await pass(20)
    expect(textsSentTo("contained")).toEqual(["ok, look again", "ok"])
    expect(new Set(attemptedKeys().slice(-2)).size).toBe(1)
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("sends equal texts under a key each, the second also when the first one's turn ended before its repeat", async () => {
    const followUps = await mountFailed("equal", "answer lost", ["ok", "ok"])
    sendFailure = null
    await pass(10_000)
    expect(followUps.current.texts).toEqual(["ok"])
    await act(() => followUps.current.send("later", [], "prompt"))
    expect(followUps.current.texts).toEqual(["ok", "later"])

    await pass(10_000)
    expect(textsSentTo("equal")).toEqual(["ok", "ok"])
    const [first, repeat, second] = attemptedKeys()
    expect(repeat).toBe(first)
    expect(second).not.toBe(first)
    endTurn("equal", "t2")
    await pass(20)
    expect(textsSentTo("equal")).toEqual(["ok", "ok", "later"])
  })

  it("sends a message taken back and held again under a new key", async () => {
    const followUps = await mountFailed("resent", "unreachable")
    act(() => void followUps.current.takeBack())
    await sendRefused(followUps, "go on")
    await pass(10_000)
    expect(textsSentTo("resent")).toEqual(["go on"])
    const [takenBack, direct, resent] = attemptedKeys()
    expect(direct).toBeUndefined()
    expect(resent).not.toBe(takenBack)
  })

  it("sends a text refused for good with its key again once a turn ends", async () => {
    await mountFailed("refused-again", "refused")
    sendFailure = null
    endTurn("refused-again", "t2")
    await pass(20)
    expect(textsSentTo("refused-again")).toEqual(["go on"])
    expect(new Set(attemptedKeys()).size).toBe(1)
  })

  /** A follow-up "go on" in flight when the user stops the turn; `answer` lets its send end. */
  async function mountStoppedInFlight(threadId: string) {
    const gate = Promise.withResolvers<void>()
    const followUps = mountFollowUps(threadId)
    await sendRefused(followUps, "go on")
    socket()
    await settle()
    vi.useFakeTimers()
    attempts.length = 0
    sendGate = gate.promise
    endTurn(threadId, "t1")
    await pass(20)
    expect(followUps.current.isSending).toBe(true)
    let takenBack: TakenBackMessage[] = []
    act(() => {
      takenBack = followUps.current.takeBack()
    })
    expect(takenBack).toEqual([])
    const answer = async (failure: SendFailure | null) => {
      sendFailure = failure
      gate.resolve()
      await pass(20)
      sendGate = null
      sendFailure = null
    }
    return { followUps, answer }
  }

  it("does not send a message again whose send failed after the user stopped it, and holds nothing behind it", async () => {
    const { followUps, answer } = await mountStoppedInFlight("stopped")
    await answer("unreachable")
    endTurn("stopped", "t2")
    await pass(30_000)
    expect(attempts).toHaveLength(1)
    const listed = { texts: ["go on"], waiting: "genai-host is not reachable. Your message is not sent again.", isSending: false }
    expect(followUps.current).toMatchObject(listed)

    await act(() => followUps.current.send("something else", [], "prompt"))
    await sendRefused(followUps, "held later")
    await pass(10_000)
    endTurn("stopped", "t3")
    await pass(20)
    expect(textsSentTo("stopped")).toEqual(["something else", "held later"])
    expect(followUps.current).toMatchObject(listed)

    let takenBack: TakenBackMessage[] = []
    act(() => {
      takenBack = followUps.current.takeBack()
    })
    expect(takenBack).toEqual([{ text: "go on", images: [] }])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("forgets a message whose send succeeded after the user stopped it", async () => {
    const { followUps, answer } = await mountStoppedInFlight("stopped-late")
    await answer(null)
    expect(textsSentTo("stopped-late")).toEqual(["go on"])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("sends a message held while the stopped one was in flight, also when no turn ends", async () => {
    const followUps = await mountFailed("stopped-behind", "unreachable")
    const gate = Promise.withResolvers<void>()
    sendGate = gate.promise
    await pass(10_000)
    act(() => void followUps.current.takeBack())
    await act(() => followUps.current.send("next", [], "prompt"))
    gate.resolve()
    await pass(20)
    sendFailure = null
    expect(followUps.current.texts).toEqual(["go on", "next"])

    await pass(10_000)
    expect(textsSentTo("stopped-behind")).toEqual(["next"])
    expect(followUps.current.texts).toEqual(["go on"])
  })

  it("leaves a message whose send the interrupt failed to be taken back when the interrupted turn ends first", async () => {
    const followUps = await mountFailed("interrupted", "unreachable")
    sendFailure = null
    endTurn("interrupted", "t2")
    await pass(20)
    expect(attempts).toHaveLength(1)
    let takenBack: TakenBackMessage[] = []
    act(() => {
      takenBack = followUps.current.takeBack()
    })
    expect(takenBack).toEqual([{ text: "go on", images: [] }])
    await pass(30_000)
    expect(textsSentTo("interrupted")).toEqual([])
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
