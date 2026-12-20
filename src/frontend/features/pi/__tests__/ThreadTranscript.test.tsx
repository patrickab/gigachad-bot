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

/** A `context-fold` message as a thread carries it: its turns by user-message number from 1, none for older output. */
function fold(id: string, kind: "qa" | "epoch", title: string, fromTurn?: number, toTurn?: number, children: string[] = []): ThreadItem {
  const details = { id, kind, title, summary: `${title} summary`, ledger: [{ id: `L-${id}`, text: `${title} decision` }], supersedes: [], fromTs: 0, toTs: 0, ...(fromTurn === undefined ? {} : { fromTurn }), ...(toTurn === undefined ? {} : { toTurn }), children, beforeChars: 4000, afterChars: 400 }
  return { kind: "harness", itemId: `fold-${id}`, harness: "pi", type: "custom/context-fold", payload: { content: `<context-fold id="${id}">`, details, display: false } }
}

const piCustom = (itemId: string, customType: string, content: string, details: Json): ThreadItem =>
  ({ kind: "harness", itemId, harness: "pi", type: `custom/${customType}`, payload: { content, details, display: true } })

const bashCall = (callId: string, command: string): ThreadItem =>
  ({ kind: "toolCall", itemId: `call-${callId}`, callId, toolName: "bash", args: { command }, result: { content: command, isError: false, images: [] } })

const shown = (text: string) => screen.queryAllByText(text).length > 0

// jsdom has no layout: content height follows the text, the viewport is 100px, scrollTop is stored as set
const scrollTops = new WeakMap<Element, number>()
/** The elements a jump scrolled into view, in order. */
let scrolled: Element[] = []
beforeEach(() => {
  vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockImplementation(function (this: HTMLElement) { return (this.textContent ?? "").length * 10 })
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockImplementation(() => 100)
  Object.defineProperty(HTMLElement.prototype, "scrollTop", {
    configurable: true,
    get(this: HTMLElement) { return scrollTops.get(this) ?? 0 },
    set(this: HTMLElement, value: number) { scrollTops.set(this, value) },
  })
  scrolled = []
  Element.prototype.scrollIntoView = function (this: Element) { scrolled.push(this) }
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  Reflect.deleteProperty(HTMLElement.prototype, "scrollTop")
  Reflect.deleteProperty(Element.prototype, "scrollIntoView")
})

describe("ThreadTranscript folded context", () => {
  // Six turns: f1 folds the first two, f2 the next two, the epoch f3 holds both
  const items = [
    ...history(6),
    fold("f1", "qa", "Canvas brainstorm", 1, 2),
    fold("f2", "qa", "Canvas UI", 3, 4),
    fold("f3", "epoch", "First canvas iteration", 1, 4, ["f1", "f2"]),
  ]

  it("hides folded turns behind one row per top-level fold and opens them level by level", () => {
    render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    expect(shown("Prompt 0")).toBe(false)
    expect(shown("Prompt 3")).toBe(false)
    expect(shown("Prompt 4")).toBe(true)
    expect(screen.queryByRole("button", { name: /Canvas brainstorm/ })).toBeNull()

    // The epoch opens into its two folds; their turns stay hidden
    fireEvent.click(screen.getByRole("button", { name: /Folded · First canvas iteration · 4 turns/ }))
    expect(screen.getByText("First canvas iteration decision")).toBeTruthy()
    expect(shown("Prompt 0")).toBe(false)

    fireEvent.click(screen.getByRole("button", { name: /Folded · Canvas brainstorm · 2 turns/ }))
    expect(shown("Prompt 0")).toBe(true)
    expect(shown("Prompt 1")).toBe(true)
    expect(shown("Prompt 2")).toBe(false)

    // Closing the epoch hides everything below it again
    fireEvent.click(screen.getByRole("button", { name: /Folded · First canvas iteration/ }))
    expect(shown("Prompt 0")).toBe(false)
    expect(screen.queryByRole("button", { name: /Canvas brainstorm/ })).toBeNull()
  })

  it("counts turns by user message, past items before the first prompt", () => {
    const leading: ThreadItem = { kind: "notice", itemId: "n0", level: "info", text: "Imported" }
    render(<ThreadTranscript transcript={transcriptOf([leading, ...history(4), fold("f1", "qa", "Setup", 2, 2)])} fileLinks={fileLinks} />)
    expect(shown("Prompt 0")).toBe(true)
    expect(shown("Prompt 1")).toBe(false)
    expect(shown("Prompt 2")).toBe(true)
  })

  it("shows a fold naming no turns where its item sits, hiding no turns and counting none", () => {
    render(<ThreadTranscript transcript={transcriptOf([...history(2), fold("f0", "qa", "Older fold")])} fileLinks={fileLinks} />)
    const row = screen.getByRole("button", { name: /Folded · Older fold/ })
    expect(row.textContent).not.toMatch(/turn/)
    expect(shown("Prompt 0")).toBe(true)
    expect(shown("Prompt 1")).toBe(true)
    fireEvent.click(row)
    expect(screen.getByText("Older fold decision")).toBeTruthy()
  })

  it("ignores a fold whose turns are not on this branch", () => {
    render(<ThreadTranscript transcript={transcriptOf([...history(3), fold("f9", "qa", "Elsewhere", 7, 8)])} fileLinks={fileLinks} />)
    expect(screen.queryByRole("button", { name: /Elsewhere/ })).toBeNull()
    expect(shown("Prompt 0")).toBe(true)
  })
})

describe("ThreadTranscript pruned context", () => {
  const summary = piCustom("prune-1", "context-prune-summary", "<context-prune-summary>\n[pruned t1]\nKept fact\n</context-prune-summary>", { toolCallRefs: [{ shortId: "t1", toolCallId: "c1" }] })
  const items: ThreadItem[] = [
    { kind: "user", itemId: "u0", text: "Prompt", images: [], contextLabels: [] },
    { kind: "reasoning", itemId: "r1", text: "plan the pruned call" },
    bashCall("c1", "echo pruned-call"),
    bashCall("c2", "echo kept-call"),
    summary,
    { kind: "assistant", itemId: "a1", text: "Done" },
  ]

  it("hides the calls a summary covers and brings them back boxed, with a jump to them", () => {
    const { container } = render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    // Only the call the agent still sees is counted, the pruned call's reasoning goes with it
    expect(screen.getByText(/Process details/).textContent).toMatch(/1 message · 1 tool call$/)
    const toggle = screen.getByRole("button", { name: /Pruned context · 1 tool call/ })

    fireEvent.click(toggle)
    expect(screen.getByText("Kept fact")).toBeTruthy()
    const box = container.querySelector("[data-pruned-call~='c1']")
    expect(box?.textContent).toMatch(/echo pruned-call/)
    expect(box?.textContent).toMatch(/Thinking/)
    expect(box?.textContent).not.toMatch(/echo kept-call/)

    act(() => fireEvent.click(screen.getByRole("button", { name: "Show in 1 answer" })))
    expect(scrolled).toContain(container.querySelector("[data-pruned-call~='c1']"))

    fireEvent.click(toggle)
    expect(container.querySelector("[data-pruned-call]")).toBeNull()
  })
})

describe("ThreadTranscript factory notices", () => {
  const QUESTION_KEY = "task:c8eb1223:question:1"
  const items: ThreadItem[] = [
    { kind: "user", itemId: "u0", text: "Start the wave", images: [], contextLabels: [] },
    piCustom("notice-question", "factory-notice", "factory: task c8eb1223 asks", { key: QUESTION_KEY, card: CARD_FIXTURES.task as unknown as Json }),
    { kind: "user", itemId: "u1", text: "Answer it", images: [], contextLabels: [] },
    piCustom("notice-decision", "factory-notice", "answered a coder", { key: "decision:1", card: CARD_FIXTURES.decision as unknown as Json }),
    fold("f1", "qa", "Wave start", 1, 1),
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

  it("shows the agent working on a sent prompt until its first output, and not on an idle thread", () => {
    const prompt: ThreadItem = { kind: "user", itemId: "u-new", text: "New prompt", images: [], contextLabels: [] }
    const { rerender } = render(<ThreadTranscript transcript={{ ...transcriptOf([...history(1), prompt]), status: "running" }} fileLinks={fileLinks} />)
    expect(screen.getByRole("status").textContent).toBe("Working…")
    const answer: ThreadItem = { kind: "assistant", itemId: "a-new", text: "First words" }
    rerender(<ThreadTranscript transcript={{ ...transcriptOf([...history(1), prompt, answer]), status: "running" }} fileLinks={fileLinks} />)
    expect(screen.queryByRole("status")).toBeNull()
    rerender(<ThreadTranscript transcript={transcriptOf([...history(1), prompt])} fileLinks={fileLinks} />)
    expect(screen.queryByRole("status")).toBeNull()
  })

  it("nests question and answer text the way the turn actions need to sit on their last line", () => {
    // chat-ui turn.css places the actions on the last line only for a markdown root inside the content's last child
    const { container } = render(<ThreadTranscript transcript={transcriptOf(history(1))} fileLinks={fileLinks} />)
    const contents = [...container.querySelectorAll(".gc-turn-content")]
    expect(contents.length).toBe(2)
    for (const content of contents) expect(content.querySelector(":scope > :last-child [data-markdown-root]")).not.toBeNull()
  })

  it("shows a part without a renderer as its content", () => {
    render(<ThreadTranscript transcript={transcriptOf([...history(1), part("unknown-tool", "plain words")])} fileLinks={fileLinks} />)
    expect(screen.getByText("plain words")).toBeTruthy()
  })
})
