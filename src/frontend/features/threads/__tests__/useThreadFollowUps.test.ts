// Messages held until the agent's turn ends: when each goes out, is sent again or is taken back, and compaction after a turn.
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import {
  addThread, backend, bodiesOf, installFakeThreadBackend, resetFakeThreadBackend, socket, type FakeRequest,
} from "@/__tests__/threadBackend"
import { threadSummary } from "@/__tests__/threadFixtures"
import { sendToThread, type OutgoingImage, type TakenBackMessage } from "@/lib/client"
import { compactAfterTurn, useFailedCompaction, useThreadFollowUps } from "../useThreadFollowUps"

/** `answer lost`: the message arrived, but nothing says so; `refused`: for good; `refused turn`: by Pi, as a turn that fails. */
type SendFailure = "outdated" | "unreachable" | "answer lost" | "refused" | "refused turn"
let sendFailure: SendFailure | null = null

/** Holds the answers to `/send` back until it resolves. */
let sendGate: Promise<void> | null = null

const arrivedKeys = new Set<string>()

type SendBody = { text: string; images: OutgoingImage[]; mode: string; message_key?: string }

/** Every body posted to `/send`, failed attempts included. */
const attempts: SendBody[] = []

/** The messages that arrived. */
const sent: { threadId: string; text: string; mode: string }[] = []

function refusal(status: number, detail: unknown): Response {
  return new Response(JSON.stringify({ detail }), { status, headers: { "Content-Type": "application/json" } })
}

const summaryOf = (threadId: string) => backend.threads.get(threadId)!.summary

/** Answers `POST /send`, as the backend does unless `sendFailure` is set. */
async function answerSend(arrived: Response, { path, body }: FakeRequest): Promise<Response> {
  const threadId = path.split("/")[2]
  const attempt = body as SendBody
  const { text, mode, message_key: key } = attempt
  attempts.push(attempt)
  if (sendGate) await sendGate
  if (sendFailure === "outdated") return refusal(503, { code: "engine_outdated", message: "The engine must be updated first" })
  if (sendFailure === "refused") return refusal(409, "The workspace ended")
  if (sendFailure === "unreachable") return refusal(503, "genai-host is not reachable")
  if (sendFailure === "refused turn") {
    const turn = `refused-${attempts.length}`
    startTurn(threadId, turn)
    failTurn(threadId, turn)
    return refusal(409, "The provider login expired")
  }
  if (key && arrivedKeys.has(key)) return arrived
  if (key && summaryOf(threadId).status === "running") return refusal(409, { code: "running", message: "The thread is running" })
  if (key) arrivedKeys.add(key)
  sent.push({ threadId, text, mode })
  if (sendFailure === "answer lost") return refusal(503, "genai-host is not reachable")
  return arrived
}

function endTurn(threadId: string, turn: string) {
  summaryOf(threadId).status = "idle"
  socket().emit(threadId, { type: "turn.ended", turn, result: { status: "completed", usage: null } })
}

function failTurn(threadId: string, turn: string) {
  summaryOf(threadId).status = "failed"
  const result = { status: "failed", reason: "error", message: "The provider login expired", usage: null } as const
  socket().emit(threadId, { type: "turn.ended", turn, result })
}

function startTurn(threadId: string, turn: string) {
  summaryOf(threadId).status = "running"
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
  addThread(threadId, { summary: threadSummary(threadId, { status: "running" }) })
  const { result, unmount } = renderHook(() => useThreadFollowUps(threadId))
  unmounts.push(unmount)
  return result
}

function takeBackFrom(followUps: ReturnType<typeof mountFollowUps>): TakenBackMessage[] {
  let takenBack: TakenBackMessage[] = []
  act(() => {
    takenBack = followUps.current.takeBack()
  })
  return takenBack
}

async function sendFromElsewhere(threadId: string, text: string) {
  await sendToThread(threadId, text, [], "prompt")
}

/** Hold a message as a view does: by a send the outdated engine refuses. */
async function sendRefused(followUps: ReturnType<typeof mountFollowUps>, text: string, images: OutgoingImage[] = []) {
  sendFailure = "outdated"
  await act(() => followUps.current.send(text, images, "followUp"))
  sendFailure = null
}

beforeAll(() => installFakeThreadBackend())

beforeEach(() => { backend.answers.set("POST /send", answerSend) })

afterEach(() => {
  unmounts.splice(0).forEach((unmount) => unmount())
  resetFakeThreadBackend()
  sent.length = 0
  sendFailure = null
  sendGate = null
  attempts.length = 0
  arrivedKeys.clear()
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

  it.each(["steer", "followUp"] as const)("sends a second message as %s when its turn started before the browser heard of it", async (queueMode) => {
    const threadId = `quick-${queueMode}`
    addThread(threadId, { summary: threadSummary(threadId, { status: "idle" }) })
    const { result: followUps } = renderHook(() => useThreadFollowUps(threadId))
    await act(() => followUps.current.send("first", [], queueMode))
    summaryOf(threadId).status = "running"
    await act(() => followUps.current.send("second", [], queueMode))
    expect(sent).toEqual([{ threadId, text: "first", mode: "prompt" }, { threadId, text: "second", mode: queueMode }])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("holds a first message that arrived without an answer and repeats it, so that it arrives once", async () => {
    vi.useFakeTimers()
    addThread("lost-first", { summary: threadSummary("lost-first", { status: "idle" }) })
    const { result: followUps } = renderHook(() => useThreadFollowUps("lost-first"))
    sendFailure = "answer lost"
    await act(() => followUps.current.send("go on", [], "steer"))
    const waiting = "genai-host is not reachable. Your message is sent again automatically."
    expect(followUps.current).toMatchObject({ texts: ["go on"], waiting })

    sendFailure = null
    await pass(10_000)
    expect(textsSentTo("lost-first")).toEqual(["go on"])
    expect(attempts).toHaveLength(2)
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  let pageCount = 0

  /** A view of the thread in a page loaded anew, which knows only what the device stored; the old page's timers are gone. */
  async function reloadPage(threadId: string) {
    unmounts.splice(0).forEach((unmount) => unmount())
    vi.clearAllTimers()
    pageCount += 1
    // The query makes it a module of its own, with no follow-ups in memory
    const page = await import(/* @vite-ignore */ `../useThreadFollowUps?page=${pageCount}`) as typeof import("../useThreadFollowUps")
    const { result, unmount } = renderHook(() => page.useThreadFollowUps(threadId))
    unmounts.push(unmount)
    return result
  }

  /** An idle thread whose first message "go on" meets `failure`; timers are fake from then on. */
  async function mountFirstFailed(threadId: string, failure: SendFailure, images: OutgoingImage[] = []) {
    vi.useFakeTimers()
    addThread(threadId, { summary: threadSummary(threadId, { status: "idle" }) })
    const { result: followUps, unmount } = renderHook(() => useThreadFollowUps(threadId))
    unmounts.push(unmount)
    sendFailure = failure
    await act(() => followUps.current.send("go on", images, "steer"))
    sendFailure = null
    return followUps
  }

  it.each([
    ["arrived", "reloaded-arrived", "answer lost"],
    ["did not arrive", "reloaded-lost", "unreachable"],
  ] as const)("still holds a prompt without an answer that %s after a reload, and delivers it once", async (_, threadId, failure) => {
    await mountFirstFailed(threadId, failure)
    const followUps = await reloadPage(threadId)
    expect(followUps.current.texts).toEqual(["go on"])

    await pass(10_000)
    expect(textsSentTo(threadId)).toEqual(["go on"])
    expect(new Set(attemptedKeys()).size).toBe(1)
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
    expect((await reloadPage(threadId)).current.texts).toEqual([])
  })

  it("still holds a prompt that was on its way when the page was reloaded", async () => {
    vi.useFakeTimers()
    addThread("reloaded-in-flight", { summary: threadSummary("reloaded-in-flight", { status: "idle" }) })
    const { result: oldPage, unmount } = renderHook(() => useThreadFollowUps("reloaded-in-flight"))
    unmounts.push(unmount)
    sendGate = new Promise(() => {})
    await act(async () => void oldPage.current.send("go on", [], "steer"))
    sendGate = null
    expect((await reloadPage("reloaded-in-flight")).current.texts).toEqual(["go on"])
    await pass(10_000)
    expect(textsSentTo("reloaded-in-flight")).toEqual(["go on"])
    expect(new Set(attemptedKeys()).size).toBe(1)
  })

  it("says after a reload that a held message lost its images", async () => {
    await mountFirstFailed("reloaded-images", "unreachable", [{ mimeType: "image/png", data: btoa("frog") }])
    const followUps = await reloadPage("reloaded-images")
    expect(followUps.current.waiting).toContain("Its images were lost")
  })

  it("does not send a prompt in one page that another page took back", async () => {
    const otherPage = await mountFirstFailed("two-pages", "unreachable")
    const followUps = await reloadPage("two-pages")
    expect(takeBackFrom(otherPage)).toEqual([{ text: "go on", images: [] }])
    await pass(10_000)
    expect(textsSentTo("two-pages")).toEqual([])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("rejects a first message without an answer that the user stopped meanwhile, and does not repeat it", async () => {
    vi.useFakeTimers()
    addThread("stopped-first", { summary: threadSummary("stopped-first", { status: "idle" }) })
    const { result: followUps } = renderHook(() => useThreadFollowUps("stopped-first"))
    const gate = Promise.withResolvers<void>()
    sendGate = gate.promise
    sendFailure = "unreachable"
    const sending = expect(followUps.current.send("go on", [], "steer")).rejects.toThrow("genai-host is not reachable")
    await pass(0)
    expect(takeBackFrom(followUps)).toEqual([])
    gate.resolve()
    await pass(30_000)
    await sending
    expect(attempts).toHaveLength(1)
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
    await act(() => followUps.current.send("later", [], "steer"))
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
    takeBackFrom(followUps)
    await sendRefused(followUps, "go on")
    await pass(10_000)
    expect(textsSentTo("resent")).toEqual(["go on"])
    const [takenBack, ...resent] = attemptedKeys()
    expect(resent).not.toContain(takenBack)
  })

  it("sends a text refused for good with its key again once a turn ends", async () => {
    await mountFailed("refused-again", "refused")
    sendFailure = null
    endTurn("refused-again", "t2")
    await pass(20)
    expect(textsSentTo("refused-again")).toEqual(["go on"])
    expect(new Set(attemptedKeys()).size).toBe(1)
  })

  it("repeats a held message once when Pi refuses it with a turn that fails, and keeps it as not sent", async () => {
    const followUps = await mountFailed("refused-turn", "unreachable")
    attempts.length = 0
    sendFailure = "refused turn"
    await pass(12_000)
    expect(attempts).toHaveLength(1)
    const waiting = "The provider login expired. Your message was not sent."
    expect(followUps.current).toMatchObject({ texts: ["go on"], waiting, isSending: false })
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
    expect(takeBackFrom(followUps)).toEqual([])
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

    await act(() => followUps.current.send("something else", [], "steer"))
    await sendRefused(followUps, "held later")
    await pass(10_000)
    endTurn("stopped", "t3")
    await pass(20)
    expect(textsSentTo("stopped")).toEqual(["something else", "held later"])
    expect(followUps.current).toMatchObject(listed)

    expect(takeBackFrom(followUps)).toEqual([{ text: "go on", images: [] }])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("lists a message the user stopped on its way after a reload, without sending it", async () => {
    await mountStoppedInFlight("stopped-reloaded")
    sendGate = null
    const followUps = await reloadPage("stopped-reloaded")
    await pass(30_000)
    expect(attempts).toHaveLength(1)
    expect(takeBackFrom(followUps)).toEqual([{ text: "go on", images: [] }])
    expect((await reloadPage("stopped-reloaded")).current.texts).toEqual([])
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
    takeBackFrom(followUps)
    await act(() => followUps.current.send("next", [], "steer"))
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
    expect(takeBackFrom(followUps)).toEqual([{ text: "go on", images: [] }])
    await pass(30_000)
    expect(textsSentTo("interrupted")).toEqual([])
  })

  it("keeps a text refused for good, with the reason, until it is taken back", async () => {
    const followUps = await mountFailed("refused", "refused")
    sendFailure = null
    await pass(30_000)
    expect(textsSentTo("refused")).toEqual([])
    expect(followUps.current).toMatchObject({ texts: ["go on"], waiting: "The workspace ended. Your message was not sent." })

    expect(takeBackFrom(followUps)).toEqual([{ text: "go on", images: [] }])
    expect(followUps.current).toMatchObject({ texts: [], waiting: null })
  })

  it("hands back text and images of every held message on takeBack and sends none of them afterwards", async () => {
    const screenshot = { mimeType: "image/png", data: btoa("frog") }
    const followUps = mountFollowUps("back")
    await sendRefused(followUps, "one", [screenshot])
    await sendRefused(followUps, "two")
    socket()
    await settle()

    expect(takeBackFrom(followUps)).toEqual([{ text: "one", images: [screenshot] }, { text: "two", images: [] }])
    expect(followUps.current.texts).toEqual([])

    endTurn("back", "t1")
    await settle()
    expect(textsSentTo("back")).toEqual([])
  })
})

describe("compactAfterTurn", () => {
  const commandsSentTo = (threadId: string) => bodiesOf("POST", `/threads/${threadId}/command`)

  it("compacts once when the turn ends, although the view that asked is gone, and not again for the next view", async () => {
    mountFollowUps("compact")
    socket()
    startTurn("compact", "t1")
    await settle()
    act(() => compactAfterTurn("compact", "replaced"))
    act(() => compactAfterTurn("compact", "keep code"))
    unmounts.splice(0).forEach((unmount) => unmount())
    await settle()
    expect(commandsSentTo("compact")).toEqual([])

    endTurn("compact", "t1")
    await settle()
    expect(commandsSentTo("compact")).toEqual([{ name: "compact", args: "keep code" }])

    mountFollowUps("compact")
    startTurn("compact", "t2")
    endTurn("compact", "t2")
    await settle()
    expect(commandsSentTo("compact")).toHaveLength(1)
  })

  it("keeps a failure for the thread's next view until it is forgotten", async () => {
    mountFollowUps("compact-fails")
    socket()
    startTurn("compact-fails", "t1")
    await settle()
    act(() => compactAfterTurn("compact-fails", ""))
    unmounts.splice(0).forEach((unmount) => unmount())
    backend.answers.set("POST /command", () => refusal(409, "The workspace ended"))
    endTurn("compact-fails", "t1")
    await settle()

    const { result, unmount } = renderHook(() => useFailedCompaction("compact-fails"))
    unmounts.push(unmount)
    expect(result.current[0]).toMatchObject({ message: "The workspace ended" })
    act(() => result.current[1]())
    expect(result.current[0]).toBeUndefined()
  })
})
