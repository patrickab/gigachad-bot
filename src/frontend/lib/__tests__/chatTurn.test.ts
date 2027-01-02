import { afterEach, describe, expect, it, vi } from "vitest"
import type { Message, ToolCallRecord } from "@/lib/domain/types"
import { buildHistory, composeUserMessage, ChatContinuedElsewhere, saveOverBase, streamChatReply } from "../chatTurn"

const REQUEST_RETRY_WINDOW_MS = 30_000

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("buildHistory", () => {
  it("sends answers without their reasoning, of every round, and leaves out an answer that is only reasoning", () => {
    const history = buildHistory([
      { role: "user", content: "what does <thought> mean?" },
      { role: "assistant", content: "<thought>\nfirst\n</thought>\n\nLooking it up.<thought>\nsecond\n</thought>\n\nA tag." },
      { role: "user", content: "and now?" },
      { role: "assistant", content: "<thought>\nstopped while thinking" },
      { role: "user", content: "go on" },
    ])

    expect(history.map((entry) => entry.role)).toEqual(["user", "assistant", "user", "user"])
    expect(history[0].content).toBe("what does <thought> mean?")
    expect(history[1].content).toContain("Looking it up.")
    expect(history[1].content).toContain("A tag.")
    expect(history[1].content).not.toMatch(/thought|first|second/)
  })

  it("repeats a question of nothing but attachments as it was sent", () => {
    const history = buildHistory([{ role: "user", content: "", hiddenContent: "the document" }, { role: "user", content: "" }])

    expect(history.map((entry) => entry.content)).toEqual([composeUserMessage("", "the document"), composeUserMessage("")])
    expect(history[1].content).not.toBe("")
  })

  it("holds the source of the latest mind map, diagram and plot of the conversation", () => {
    const drawn = (name: string, detail: ToolCallRecord["detail"]): ToolCallRecord => ({ id: name, name, arguments: {}, status: "done", detail })
    const history = buildHistory([
      { role: "assistant", content: "", tool_calls: [drawn("diagram", { mermaid: "flowchart TD\n  Old" })] },
      {
        role: "assistant", content: "Drawn.", tool_calls: [
          drawn("mindmap", { mindmap: "# Topic" }),
          drawn("diagram", { mermaid: "flowchart TD\n  New" }),
          drawn("sandbox_plot", { script: "fig = go.Figure()" }),
        ],
      },
      { role: "assistant", content: "Drawn without a script.", tool_calls: [drawn("sandbox_plot", { figure: { data: [] } })] },
    ])

    expect(history.map((entry) => entry.content)).toEqual([
      "Drawn.\n\n# Topic\n\n```mermaid\nflowchart TD\n  New\n```\n\n```python\nfig = go.Figure()\n```",
      "Drawn without a script.",
    ])
  })
})

describe("streamChatReply", () => {
  /** An answer that delivers `sent`, then ends or breaks with `failure`. */
  function reply(sent: string, failure?: Error): Response {
    const chunks = [new TextEncoder().encode(sent)]
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        const chunk = chunks.shift()
        if (chunk) controller.enqueue(chunk)
        else if (failure) controller.error(failure)
        else controller.close()
      },
    })
    return new Response(body)
  }

  function stubFetch(send: () => Promise<Response>) {
    const fetch = vi.fn((_url: string, _init: RequestInit) => send())
    vi.stubGlobal("fetch", fetch)
    return fetch
  }

  async function ask(): Promise<Message> {
    const answer: Message = { role: "assistant", content: "" }
    await streamChatReply({ model: "m", chat_id: "c1", user_msg: "why?", img_paths: [] }, answer, {
      onAnswer: () => {}, onUsage: () => {}, onAbortable: () => {},
    })
    return answer
  }

  const unreachable = () => new TypeError("Failed to fetch")
  const completeReply = "event: token\ndata: Hi\n\nevent: done\ndata: \n\n"

  it("waits for a backend out of reach only as long as one request does", async () => {
    vi.useFakeTimers()
    stubFetch(async () => { throw unreachable() })
    const start = Date.now()

    const asked = ask()
    await vi.runAllTimersAsync()

    expect((await asked).failure).toBe("Failed to fetch")
    expect(Date.now() - start).toBeLessThanOrEqual(REQUEST_RETRY_WINDOW_MS)
  })

  it("sends the request again when a stale connection took longer than the retry window to fail", async () => {
    vi.useFakeTimers()
    let isStale = true
    stubFetch(async () => {
      if (!isStale) return reply(completeReply)
      isStale = false
      await new Promise((resolve) => setTimeout(resolve, 2 * REQUEST_RETRY_WINDOW_MS))
      throw unreachable()
    })

    const asked = ask()
    await vi.runAllTimersAsync()

    expect(await asked).toEqual({ role: "assistant", content: "Hi" })
  })

  it("sends the request again over a fresh connection when the reply dies before its first event", async () => {
    const replies = [reply("", new TypeError("network error")), reply(completeReply)]
    const fetch = stubFetch(async () => replies.shift()!)

    expect(await ask()).toEqual({ role: "assistant", content: "Hi" })

    const [first, second] = fetch.mock.calls.map(([, init]) => init)
    expect(second.body).toBe(first.body)
    // Browsers keep requests with and without credentials on separate connections
    expect(second.credentials).not.toBe(first.credentials)
  })

  it("sends the request once when the reply dies after its first event", async () => {
    const fetch = stubFetch(async () => reply("event: token\ndata: Hi\n\n", new TypeError("network error")))

    expect((await ask()).failure).toBe("network error")

    expect(fetch).toHaveBeenCalledTimes(1)
  })

  it.each([
    { name: "an error event", end: "event: error\ndata: gone\n\n", failure: undefined, shown: "gone" },
    { name: "a transport failure", end: "", failure: new TypeError("gone"), shown: "gone" },
    { name: "an end without `done`", end: "", failure: undefined, shown: "The connection ended before the reply was complete" },
  ])("marks a reply broken by $name beside its text, which alone reaches the model", async ({ end, failure, shown }) => {
    stubFetch(async () => reply(`event: token\ndata: Half\n\n${end}`, failure))

    const answer = await ask()

    expect(answer).toEqual({ role: "assistant", content: "Half", failure: shown })
    expect(buildHistory([answer])).toEqual([{ role: "assistant", content: "Half" }])
  })
})

describe("saveOverBase", () => {
  const target = { historyFile: "chat.json", projectSlug: null, chatId: "c1", title: "Chat" }
  const turn = (text: string): Message[] => [{ role: "user", content: text }, { role: "assistant", content: `re: ${text}` }]
  const base = { messages: turn("a"), revision: "1" }

  type StoredChat = { messages: Message[]; revision: number }

  /** One stored chat (null: deleted) that refuses a stale revision. `afterWrite` runs between storing a save and answering it. */
  function stubBackend(initial: StoredChat | null, afterWrite: () => void = () => {}) {
    const backend = { chat: initial, writeCount: 0 }
    const answer = (status: number, body: object) =>
      new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
    vi.stubGlobal("fetch", vi.fn(async (_url: string, init: RequestInit) => {
      const { chat } = backend
      if (init.method === "GET") {
        return chat ? answer(200, { ...chat, revision: String(chat.revision) }) : answer(404, { detail: "Chat history not found" })
      }
      const { messages, expected_revision } = JSON.parse(init.body as string)
      if (!chat || expected_revision !== String(chat.revision)) return answer(412, { detail: "stale" })
      const revision = chat.revision + 1
      backend.chat = { messages, revision }
      backend.writeCount++
      afterWrite()
      return answer(200, { status: "ok", revision: String(revision) })
    }))
    return backend
  }

  const added = [...turn("a"), ...turn("mine")]
  const continuedElsewhere = [...turn("a"), ...turn("theirs")]
  const bothSides = [...continuedElsewhere, ...turn("mine")]

  it.each([
    { name: "current", stored: { messages: turn("a"), revision: 1 }, expected: { messages: added, revision: "2" }, writeCount: 1 },
    { name: "already saved", stored: { messages: added, revision: 2 }, expected: { messages: added, revision: "2" }, writeCount: 0 },
    { name: "revision changed without a changed message", stored: { messages: turn("a"), revision: 4 }, expected: { messages: added, revision: "5" }, writeCount: 1 },
    { name: "continued elsewhere with added turns", stored: { messages: continuedElsewhere, revision: 2 }, expected: { messages: bothSides, revision: "3" }, writeCount: 1 },
  ])("answers what the file holds: $name", async ({ stored, expected, writeCount }) => {
    const backend = stubBackend(stored)

    expect(await saveOverBase(target, base, added)).toEqual(expected)

    expect(backend.chat).toEqual({ messages: expected.messages, revision: Number(expected.revision) })
    expect(backend.writeCount).toBe(writeCount)
  })

  describe("of a turn stored with its question alone", () => {
    const asked: Message[] = [{ role: "user", content: "mine" }, { role: "assistant", content: "" }]
    const baseWithQuestion = { messages: [...turn("a"), ...asked], revision: "1" }

    it.each([
      { name: "only it was stored, its answer lost", before: base, stored: baseWithQuestion.messages, expected: added },
      { name: "another device continued the chat", before: baseWithQuestion, stored: [...baseWithQuestion.messages, ...turn("theirs")], expected: [...added, ...turn("theirs")] },
    ])("puts the answer into its pair: $name", async ({ before, stored, expected }) => {
      const backend = stubBackend({ messages: stored, revision: 2 })

      await saveOverBase(target, before, added)

      expect(backend.chat?.messages).toEqual(expected)
    })
  })

  it("stores a changed attachment although the chat's revision moved or another device continued it", async () => {
    const question = (active: boolean): Message => ({ role: "user", content: "Look", attachments: [{ name: "cat.gif", mime: "image/gif", url: "/cat.gif", active }] })
    const answer: Message = { role: "assistant", content: "A cat." }
    const backend = stubBackend({ messages: [question(true), answer], revision: 2 })

    const saved = await saveOverBase(target, { messages: [question(true), answer], revision: "1" }, [question(false), answer])
    expect(backend.chat?.messages).toEqual([question(false), answer])

    backend.chat = { messages: [question(false), answer, ...turn("theirs")], revision: 7 }
    await saveOverBase(target, saved, [question(true), answer])
    expect(backend.chat.messages).toEqual([question(true), answer, ...turn("theirs")])
  })

  const notes = { name: "notes.md", mime: "text/markdown", url: "/notes.md", active: true, content: "old" }

  it.each([
    { change: "edited", attachments: [{ ...notes, content: "edited" }] },
    { change: "switched off", attachments: [{ ...notes, active: false }] },
    { change: "removed", attachments: [] },
  ])("keeps an attachment another device $change while the reply streamed here", async ({ attachments }) => {
    const chat = (attached: Message["attachments"], reply: string): Message[] =>
      [{ role: "user", content: "Look", attachments: attached }, { role: "assistant", content: "Notes." }, { role: "user", content: "next" }, { role: "assistant", content: reply }]
    const backend = stubBackend({ messages: chat(attachments, ""), revision: 3 })

    await saveOverBase(target, { messages: chat([notes], ""), revision: "2" }, chat([notes], "Done."))

    expect(backend.chat?.messages).toEqual(chat(attachments, "Done."))
  })

  const reference = { ...notes, vaultPath: "/notes.md" }
  const reread = { ...reference, content: "new" }

  it.each([
    { name: "their removal over a re-read reference", before: reference, mine: [reread], theirs: [], expected: [] },
    { name: "their switch-off over a re-read reference", before: reference, mine: [reread], theirs: [{ ...reference, active: false }], expected: [{ ...reference, active: false }] },
    { name: "their newer text of a reference not re-read here", before: reference, mine: [reference], theirs: [reread], expected: [reread] },
    { name: "the re-read text when they left the reference alone", before: reference, mine: [reread], theirs: [reference], expected: [reread] },
    { name: "this user's switch-off of a re-read reference", before: reference, mine: [{ ...reread, active: false }], theirs: [], expected: [{ ...reread, active: false }] },
    { name: "this user's edit of an attachment that is no reference", before: notes, mine: [{ ...notes, content: "edited" }], theirs: [], expected: [{ ...notes, content: "edited" }] },
  ])("keeps $name", async ({ before, mine, theirs, expected }) => {
    const chat = (attachments: Message["attachments"]): Message[] =>
      [{ role: "user", content: "Look", attachments }, { role: "assistant", content: "Notes." }]
    const backend = stubBackend({ messages: [...chat(theirs), ...turn("theirs")], revision: 2 })

    await saveOverBase(target, { messages: chat([before]), revision: "1" }, [...chat(mine), ...turn("mine")])

    expect(backend.chat?.messages).toEqual([...chat(expected), ...turn("theirs"), ...turn("mine")])
  })

  it("stores each turn once when an earlier save landed although every answer to it was lost", async () => {
    const backend = stubBackend({ messages: added, revision: 2 })
    const withLaterTurn = [...added, ...turn("later")]

    expect(await saveOverBase(target, base, withLaterTurn)).toEqual({ messages: withLaterTurn, revision: "3" })

    expect(backend.chat?.messages).toEqual(withLaterTurn)
  })

  it("does not bring back turns another device removed from the base", async () => {
    const backend = stubBackend({ messages: turn("a"), revision: 2 })
    const longerBase = { messages: [...turn("a"), ...turn("removed")], revision: "1" }

    await saveOverBase(target, longerBase, [...longerBase.messages, ...turn("mine")])

    expect(backend.chat?.messages).toEqual(added)
  })

  it("refuses an edited turn of a chat continued elsewhere and writes nothing", async () => {
    const backend = stubBackend({ messages: continuedElsewhere, revision: 2 })

    await expect(saveOverBase(target, base, turn("a, edited"))).rejects.toBeInstanceOf(ChatContinuedElsewhere)

    expect(backend.chat).toEqual({ messages: continuedElsewhere, revision: 2 })
    expect(backend.writeCount).toBe(0)
  })

  it("rejects with the read's 404 when the file is gone and does not recreate it", async () => {
    const backend = stubBackend(null)

    await expect(saveOverBase(target, base, added)).rejects.toMatchObject({ name: "ApiError", status: 404 })

    expect(backend.chat).toBeNull()
  })

  it("adds the turns once when the answer to the save that added them is lost", async () => {
    let isAnswerLost = false
    const backend = stubBackend({ messages: continuedElsewhere, revision: 2 }, () => {
      if (isAnswerLost) return
      isAnswerLost = true
      throw new TypeError("Failed to fetch")
    })

    expect(await saveOverBase(target, base, added)).toEqual({ messages: bothSides, revision: "3" })

    expect(backend.chat?.messages).toEqual(bothSides)
  })
})
