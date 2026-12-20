// The transcript's view of context edits from neutral thread items, as any harness with `contextFold` / `contextPrune` sends
// them: folds hide their turns behind one row, prunes hide their calls until opened. Also the skill fold of a prompt.
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { ThreadContextFold, ThreadItem, Transcript } from "@/lib/client"
import { ThreadTranscript } from "../ThreadTranscript"

const fileLinks = { base: "/repo", open: () => {} }

function history(turnCount: number): ThreadItem[] {
  return Array.from({ length: turnCount }, (_, index): ThreadItem[] => [
    { kind: "user", itemId: `u${index}`, text: `Prompt ${index}`, images: [], contextLabels: [] },
    { kind: "assistant", itemId: `a${index}`, text: `Answer ${index}` },
  ]).flat()
}

const transcriptOf = (items: ThreadItem[]): Transcript => ({ items, streaming: null, status: "idle", dialog: null })

/** A fold of turns `fromTurn` to `toTurn` (0-based) of `history`. */
function fold(title: string, fromTurn: number, toTurn: number, children: ThreadContextFold[] = []): ThreadContextFold {
  return { fromItemId: `u${fromTurn}`, toItemId: `a${toTurn}`, summary: `${title} summary`, freedTokens: 900, freedTokensEstimated: true, title, ledger: [`${title} decision`], children }
}

const foldItem = (itemId: string, contextFold: ThreadContextFold): ThreadItem => ({ kind: "contextFolded", itemId, ...contextFold })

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

describe("folded context", () => {
  // Six turns: the first fold holds turns 0-1, the second 2-3, the epoch both
  const brainstorm = fold("Canvas brainstorm", 0, 1)
  const canvasUi = fold("Canvas UI", 2, 3)
  const items: ThreadItem[] = [
    ...history(6),
    foldItem("fold-1", brainstorm),
    foldItem("fold-2", canvasUi),
    foldItem("fold-3", fold("First canvas iteration", 0, 3, [brainstorm, canvasUi])),
  ]

  it("hides folded turns behind one row with title and ledger, and opens an epoch into its earlier folds", () => {
    render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    expect(shown("Prompt 0")).toBe(false)
    expect(shown("Prompt 3")).toBe(false)
    expect(shown("Prompt 4")).toBe(true)
    expect(screen.queryByRole("button", { name: /Canvas brainstorm/ })).toBeNull()

    // The epoch opens into its two folds; their turns stay hidden
    fireEvent.click(screen.getByRole("button", { name: /^Folded · First canvas iteration · 4 turns · ~\S+ → \S+ tok$/ }))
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

  it("shows the context before and after, estimating the freed tokens from the folded items when the harness reports none", () => {
    const unmeasured = { ...fold("Setup", 0, 0), freedTokens: null, freedTokensEstimated: undefined, summary: "", ledger: [] }
    const longHistory: ThreadItem[] = [
      { kind: "user", itemId: "u0", text: "x".repeat(4000), images: [], contextLabels: [] },
      { kind: "assistant", itemId: "a0", text: "y".repeat(4000) },
      ...history(2).slice(2),
    ]
    render(<ThreadTranscript transcript={transcriptOf([...longHistory, foldItem("fold-1", unmeasured)])} fileLinks={fileLinks} />)
    expect(screen.getByRole("button", { name: "Folded · Setup · 1 turn · ~2k → 0 tok" })).toBeTruthy()
  })

  it("ignores a fold whose range is not in the transcript", () => {
    const elsewhere = { ...fold("Elsewhere", 0, 1), fromItemId: "gone" }
    render(<ThreadTranscript transcript={transcriptOf([...history(3), foldItem("fold-9", elsewhere)])} fileLinks={fileLinks} />)
    expect(screen.queryByRole("button", { name: /Elsewhere/ })).toBeNull()
    expect(shown("Prompt 0")).toBe(true)
  })
})

describe("pruned context", () => {
  const items: ThreadItem[] = [
    { kind: "user", itemId: "u0", text: "Prompt", images: [], contextLabels: [] },
    { kind: "reasoning", itemId: "r1", text: "plan the pruned call" },
    bashCall("c1", "echo pruned-call"),
    bashCall("c2", "echo kept-call"),
    { kind: "contextPruned", itemId: "prune-1", callIds: ["c1"], summary: "Kept fact", freedTokens: 1200 },
    { kind: "assistant", itemId: "a1", text: "Done" },
  ]

  it("hides the calls a summary covers and brings them back boxed, with a jump to them", () => {
    const { container } = render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    // Only the call the agent still sees is counted, the pruned call's reasoning goes with it
    expect(screen.getByText(/Process details/).textContent).toMatch(/1 message · 1 tool call$/)
    const toggle = screen.getByRole("button", { name: "Pruned context · 1 tool call · ~1.21k → 5 tok" })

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

describe("skill fold", () => {
  it("shows a prompt opening with a skill block as a skill fold before its text", () => {
    const prompt = '<skill name="review" location="/skills/review/SKILL.md">\nRead every diff line.\n</skill>\n\nReview my change'
    const items: ThreadItem[] = [
      { kind: "user", itemId: "u0", text: prompt, images: [], contextLabels: [] },
      { kind: "assistant", itemId: "a0", text: "Reviewed" },
    ]
    render(<ThreadTranscript transcript={transcriptOf(items)} fileLinks={fileLinks} />)
    expect(shown("Review my change")).toBe(true)
    expect(shown("Read every diff line.")).toBe(false)

    fireEvent.click(screen.getByRole("button", { name: "Skill · review" }))
    expect(shown("Read every diff line.")).toBe(true)
  })
})
