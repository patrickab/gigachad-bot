import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { Json, ThreadItem, Transcript } from "@/lib/client"
import { ThreadTranscript } from "../ThreadTranscript"
import { CARD_FIXTURES } from "./factoryCardFixtures"

const fileLinks = { base: "/repo", open: () => {} }
const AT = "2026-01-01T00:00:00Z"

function history(turnCount: number): ThreadItem[] {
  return Array.from({ length: turnCount }, (_, index): ThreadItem[] => [
    { kind: "user", itemId: `u${index}`, text: `Prompt ${index}`, images: [], contextLabels: [] },
    { kind: "assistant", itemId: `a${index}`, text: `Answer ${index}` },
  ]).flat()
}

const transcriptOf = (items: ThreadItem[]): Transcript => ({ items, streaming: null, status: "idle", dialog: null })

const piCustom = (itemId: string, customType: string, content: string, details: Json): ThreadItem =>
  ({ kind: "harness", itemId, harness: "pi", type: `custom/${customType}`, payload: { content, details, display: true } })

/** The elements a jump scrolled into view, in order. */
let scrolled: Element[] = []
beforeEach(() => {
  scrolled = []
  Element.prototype.scrollIntoView = function (this: Element) { scrolled.push(this) }
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  Reflect.deleteProperty(Element.prototype, "scrollIntoView")
})

describe("ThreadTranscript factory notices", () => {
  const QUESTION_KEY = "task:c8eb1223:question:1"
  const items: ThreadItem[] = [
    { kind: "user", itemId: "u0", text: "Start the wave", images: [], contextLabels: [] },
    piCustom("notice-question", "factory-notice", "factory: task c8eb1223 asks", { key: QUESTION_KEY, card: CARD_FIXTURES.task as unknown as Json }),
    { kind: "user", itemId: "u1", text: "Answer it", images: [], contextLabels: [] },
    piCustom("notice-decision", "factory-notice", "answered a coder", { key: "decision:1", card: CARD_FIXTURES.decision as unknown as Json }),
    { kind: "contextFolded", itemId: "fold-1", fromItemId: "u0", toItemId: "notice-question", summary: "Wave start summary", freedTokens: null, title: "Wave start" },
  ]

  it("jumps from a decision to the notice it answers, opening the fold that hides it", () => {
    const { container } = render(<ThreadTranscript transcript={{ ...transcriptOf(items), status: "running" }} fileLinks={fileLinks} />)
    const noticeSelector = `[data-factory-notice='${QUESTION_KEY}']`
    expect(container.querySelector(noticeSelector)).toBeNull()

    act(() => fireEvent.click(screen.getByRole("button", { name: "Show what this answers" })))
    const notice = container.querySelector(noticeSelector)
    expect(notice).not.toBeNull()
    expect(scrolled).toContain(notice)
    expect(screen.getByRole("button", { name: /Folded · Wave start/ }).getAttribute("aria-expanded")).toBe("true")
  })
})

describe("ThreadTranscript UI parts", () => {
  const part = (tool: string, content: Json): ThreadItem =>
    ({ kind: "uiPart", itemId: `ui-part:${tool}`, tool, toolCallId: null, at: AT, content })

  it("shows a shell run as its command and output, with what the model gets of it", () => {
    const run = part("shell", { command: "git status", output: "clean", exitCode: 1, truncated: true, context: true, contextPending: true })
    render(<ThreadTranscript transcript={transcriptOf([...history(1), run])} fileLinks={fileLinks} />)
    expect(screen.getByText("$ git status")).toBeTruthy()
    expect(screen.getByText("clean")).toBeTruthy()
    expect(screen.getByText("exit 1 · output truncated · goes with the next message")).toBeTruthy()
  })

  it("shows a part without a renderer as its content", () => {
    render(<ThreadTranscript transcript={transcriptOf([...history(1), part("unknown-tool", "plain words")])} fileLinks={fileLinks} />)
    expect(screen.getByText("plain words")).toBeTruthy()
  })
})
