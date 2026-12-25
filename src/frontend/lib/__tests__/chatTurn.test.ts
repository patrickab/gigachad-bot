// The history a chat sends with its next message, a reply that fails while it streams, and the save that keeps turns another
// device stored meanwhile.
// - The backend is a stubbed `fetch`; for saves it is one stored chat, refusing a stale `expected_revision` as the real one does
import { afterEach, describe, expect, it, vi } from "vitest"
import type { Message, ToolCallRecord } from "@/lib/domain/types"
import { answerText, splitAnswer } from "../answerSegments"
import { buildHistory, ChatContinuedElsewhere, saveOverBase, streamChatReply } from "../chatTurn"

afterEach(() => { vi.unstubAllGlobals() })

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
  const openReasoning = "event: token\ndata: <thought>\ndata: weighing it\n\n"

  /** A chat stream that delivers `sent`, then ends or breaks with `failure`. */
  function stubReply(sent: string, failure?: Error) {
    const chunks = [new TextEncoder().encode(sent)]
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        const chunk = chunks.shift()
        if (chunk) controller.enqueue(chunk)
        else if (failure) controller.error(failure)
        else controller.close()
      },
    })
    vi.stubGlobal("fetch", vi.fn(async () => new Response(body)))
  }

  it.each([
    { name: "an error event", sent: `${openReasoning}event: error\ndata: gone\n\n`, failure: undefined },
    { name: "a transport failure", sent: openReasoning, failure: new TypeError("gone") },
  ])("leaves $name inside open reasoning in the answer text", async ({ sent, failure }) => {
    stubReply(sent, failure)
    const answer: Message = { role: "assistant", content: "" }

    await streamChatReply({ model: "m", chat_id: "c1", user_msg: "why?", img_paths: [] }, answer, {
      onAnswer: () => {}, onUsage: () => {}, onAbortable: () => {},
    })

    expect(answerText(answer.content)).toBe("Error: gone")
    expect(splitAnswer(answer.content)[0]).toEqual({ kind: "reasoning", text: "weighing it", isUnfinished: false })
  })
})

describe("saveOverBase", () => {
  const target = { historyFile: "chat.json", projectSlug: null, chatId: "c1", title: "Chat" }
  const turn = (text: string): Message[] => [{ role: "user", content: text }, { role: "assistant", content: `re: ${text}` }]
  const base = { messages: turn("a"), revision: "1" }

  type StoredChat = { messages: Message[]; revision: number }

  /** The stored chat (null: deleted). `afterWrite` runs once a save is stored and before it is answered. */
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
