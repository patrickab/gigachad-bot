import { describe, expect, it } from "vitest"
import type { ThreadItem, ThreadStatus, ThreadSummary, Transcript } from "@/features/threads/types"
import { parseSideQuestion, sideQuestionText, sideQuestionThread } from "../btw"

const fork = { threadId: "fork-1", createdAt: "2026-01-01T00:00:00Z" } as ThreadSummary

const user = (itemId: string, text: string): ThreadItem => ({ itemId, kind: "user", text, images: [], contextLabels: [] })
const assistant = (itemId: string, text: string): ThreadItem => ({ itemId, kind: "assistant", text })

function transcript(items: ThreadItem[], status: ThreadStatus = "idle", streaming: string | null = null): Transcript {
  return { items, status, dialog: null, streaming: streaming === null ? null : assistant("streaming", streaming) }
}

describe("parseSideQuestion", () => {
  it.each([
    ["/btw why?", "why?"],
    ["  /btw  two\nlines ", "two\nlines"],
    ["/btw", null],
    ["/btw-cancel 1", null],
    ["why?", null],
  ])("%j -> %j", (text, question) => {
    expect(parseSideQuestion(text)).toBe(question)
  })
})

describe("sideQuestionThread", () => {
  const inherited = [user("u0", "main question"), assistant("a0", "main answer")]

  it("reads only the marked exchanges, the history inherited from the thread left out", () => {
    const items = [...inherited, user("u1", sideQuestionText("why?")), assistant("a1", "because"), user("u2", sideQuestionText("and?")), assistant("a2", "more")]

    const thread = sideQuestionThread(fork, transcript(items), undefined, undefined)

    expect(thread).toMatchObject({ question: "why?", answer: "because", status: "done" })
    expect(thread?.followUps).toMatchObject([{ question: "and?", answer: "more", status: "done" }])
  })

  it("streams the running answer into the newest exchange", () => {
    const items = [user("u1", sideQuestionText("why?")), assistant("a1", "because"), user("u2", sideQuestionText("and?"))]

    const thread = sideQuestionThread(fork, transcript(items, "running", "partial"), undefined, undefined)

    expect(thread).toMatchObject({ answer: "because", status: "streaming" })
    expect(thread?.followUps).toMatchObject([{ answer: "partial", status: "streaming" }])
  })

  it("shows a just-asked question as streaming until its transcript holds it", () => {
    expect(sideQuestionThread(fork, transcript(inherited), "why?", undefined)).toMatchObject({ question: "why?", status: "streaming" })
  })

  it("marks a failed send as the newest exchange's error", () => {
    expect(sideQuestionThread(fork, undefined, "why?", "engine down")).toMatchObject({ status: "error", error: "engine down" })
  })

  it("has nothing to show for a fork without a question", () => {
    expect(sideQuestionThread(fork, transcript(inherited), undefined, undefined)).toBeNull()
  })
})
