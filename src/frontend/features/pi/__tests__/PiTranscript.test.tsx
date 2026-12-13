import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { PiTranscript } from "../PiTranscript"
import { clearPiSearchHit, focusPiSearchHit, usePiSearchFocus } from "../searchFocus"
import type { Attachment } from "@/lib/domain/types"
import { EMPTY_TRANSCRIPT, transcriptReducer, type SessionEntry, type Transcript } from "../transcript"
import type { AgentMessage, AssistantMessage } from "../types"

// The hits of the whole session are read through the API: a failure keeps the listed ones
vi.mock("@/lib/backend/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/backend/api")>(),
  fetchPiSessionMatches: () => Promise.reject(new Error("offline")),
}))

const preview = vi.hoisted(() => ({ shown: null as Attachment | null }))
vi.mock("@/features/chat/preview/AttachmentPreview", () => ({
  AttachmentPreview: ({ attachment }: { attachment: Attachment | null }) => {
    preview.shown = attachment
    return attachment ? <div data-testid="lightbox">{attachment.url}</div> : null
  },
}))

const fileLinks = { base: "/repo", open: () => {} }

function history(turnCount: number): AgentMessage[] {
  return Array.from({ length: turnCount }, (_, index): AgentMessage[] => [
    { role: "user", content: `Prompt ${index}`, timestamp: index * 10 },
    { role: "assistant", content: [{ type: "text", text: `Answer ${index}` }], provider: "anthropic", model: "claude", stopReason: "stop", timestamp: index * 10 + 1 },
  ]).flat()
}

function transcriptOf(messages: AgentMessage[], extra: Partial<Transcript> = {}): Transcript {
  return { ...EMPTY_TRANSCRIPT, messages, entryIds: messages.map((_, index) => `e${index}`), ...extra }
}

// jsdom has no layout: content height follows the text, the viewport is 100px, scrollTop is stored as set
const scrollTops = new WeakMap<Element, number>()
beforeEach(() => {
  vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockImplementation(function (this: HTMLElement) { return (this.textContent ?? "").length * 10 })
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockImplementation(() => 100)
  Object.defineProperty(HTMLElement.prototype, "scrollTop", {
    configurable: true,
    get(this: HTMLElement) { return scrollTops.get(this) ?? 0 },
    set(this: HTMLElement, value: number) { scrollTops.set(this, value) },
  })
})
afterEach(() => {
  vi.restoreAllMocks()
  Reflect.deleteProperty(HTMLElement.prototype, "scrollTop")
})

describe("PiTranscript window", () => {
  it("offers branching from a settled turn's last persisted entry", () => {
    const onBranch = vi.fn()
    render(<PiTranscript transcript={transcriptOf(history(2))} fileLinks={fileLinks} onBranch={onBranch} />)
    fireEvent.click(screen.getByRole("button", { name: "Branch session from this point" }))
    expect(onBranch).toHaveBeenCalledWith("e3")
  })
})

describe("PiTranscript entry edits", () => {
  const entry = (id: string, parentId: string | null, fields: Record<string, unknown>): SessionEntry => ({ id, parentId, timestamp: "2026-11-19T19:02:30.251Z", type: "message", ...fields })
  const assistant = (fields: Partial<AssistantMessage>): AssistantMessage => ({ role: "assistant", content: [], provider: "anthropic", model: "claude-haiku-4-5", stopReason: "stop", timestamp: 2, ...fields })
  const snapshotOf = (entries: SessionEntry[]): Transcript =>
    transcriptReducer(EMPTY_TRANSCRIPT, { kind: "snapshot", entries: { entries, leafId: entries.at(-1)!.id }, running: false, queue: { steering: [], followUp: [] } })

  it("shows an attempt Pi's auto-retry omitted as one quiet line before the retry's answer", () => {
    // Shaped like a real session: the failed attempt, Pi's `context_edit` omitting it, then the retry
    const transcript = snapshotOf([
      entry("u1", null, { message: { role: "user", content: "Reply with just: ok", timestamp: 1 } }),
      entry("9d1d64ed", "u1", { message: assistant({ stopReason: "error", errorMessage: "Request timed out.", timestamp: 2 }) }),
      entry("edit1", "9d1d64ed", { type: "context_edit", targetId: "9d1d64ed", replacement: null }),
      entry("a2", "edit1", { message: assistant({ content: [{ type: "text", text: "ok" }], timestamp: 3 }) }),
    ])
    render(<PiTranscript transcript={transcript} fileLinks={fileLinks} />)
    expect(screen.getByText("Retried after: Request timed out")).toBeTruthy()
    expect(screen.getByText("ok")).toBeTruthy()
    expect(screen.queryByText("Request timed out.")).toBeNull()
    expect(screen.queryByText(/Omitted from context/)).toBeNull()
  })

  it("keeps the omitted marker on an omitted answer that did not fail", () => {
    const transcript = snapshotOf([
      entry("u1", null, { message: { role: "user", content: "Hi", timestamp: 1 } }),
      entry("a1", "u1", { message: assistant({ content: [{ type: "text", text: "Hello" }] }) }),
      entry("edit1", "a1", { type: "context_edit", targetId: "a1", replacement: null }),
    ])
    render(<PiTranscript transcript={transcript} fileLinks={fileLinks} />)
    expect(screen.getByText("Omitted from context")).toBeTruthy()
    expect(screen.getByText("Hello")).toBeTruthy()
    expect(screen.queryByText(/Retried after/)).toBeNull()
  })
})

describe("PiTranscript search hit", () => {
  const hit = (entryId: string, ordinal = 0) => ({ entryId, ordinal, quality: 1, before: "", match: "needle", after: "" })
  /** Highlight registry and the calls jsdom lacks. */
  const registry = new Map<string, { ranges: Range[] }>()
  let scrolled: Element[]

  beforeEach(() => {
    registry.clear()
    scrolled = []
    class FakeHighlight { ranges: Range[]; constructor(...ranges: Range[]) { this.ranges = ranges } add(range: Range) { this.ranges.push(range) } }
    vi.stubGlobal("Highlight", FakeHighlight)
    Object.defineProperty(CSS, "highlights", { configurable: true, value: registry })
    Object.defineProperty(CSS, "escape", { configurable: true, value: (value: string) => value })
    Element.prototype.scrollIntoView = function (this: Element) { scrolled.push(this) }
    Element.prototype.scrollTo = () => {}
    Range.prototype.getBoundingClientRect = () => new DOMRect(0, 40, 10, 10)
  })
  afterEach(() => {
    clearPiSearchHit()
    vi.unstubAllGlobals()
    Reflect.deleteProperty(CSS, "highlights")
  })

  function Harness({ transcript }: { transcript: Transcript }) {
    return <PiTranscript transcript={transcript} fileLinks={fileLinks} search={usePiSearchFocus("s1")} />
  }

  /** The text each painted range covers. */
  const painted = (name: string) => registry.get(name)?.ranges.map((range) => range.toString())

  it("widens the window and opens the turn, scrolls to the hit and paints every hit with the current one apart", () => {
    const messages = history(45)
    messages[0] = { role: "user", content: "an old needle here", timestamp: 0 }
    messages[1] = { role: "assistant", content: [{ type: "text", text: "needle one, needle two" }], provider: "anthropic", model: "claude", stopReason: "stop", timestamp: 1 }
    render(<Harness transcript={transcriptOf(messages)} />)
    expect(screen.queryByText("Answer 0")).toBeNull()

    act(() => focusPiSearchHit("s1", "needle", hit("e1", 1), [hit("e0"), hit("e1", 1)]))

    // Turn 0 was out of the window and collapsed: now mounted and open, its answer text rendered
    expect(screen.getByText(/needle one, needle two/)).toBeTruthy()
    expect(scrolled.at(-1)?.textContent).toContain("needle one, needle two")
    expect(painted("pi-search")).toEqual(["needle", "needle", "needle"])
    expect(painted("pi-search-current")).toHaveLength(1)
    expect(registry.get("pi-search-current")?.ranges[0].startContainer.textContent).toContain("needle one, needle two")
    expect(screen.getByText("2 / 2")).toBeTruthy()
  })

  it("steps through the hits with Enter and Shift+Enter, clears on Escape, and leaves text fields alone", () => {
    const messages = history(2)
    messages[0] = { role: "user", content: "needle", timestamp: 0 }
    messages[3] = { role: "assistant", content: [{ type: "text", text: "a needle" }], provider: "anthropic", model: "claude", stopReason: "stop", timestamp: 3 }
    render(<><Harness transcript={transcriptOf(messages)} /><textarea aria-label="composer" /></>)
    act(() => focusPiSearchHit("s1", "needle", hit("e0"), [hit("e0"), hit("e3")]))
    expect(screen.getByText("1 / 2")).toBeTruthy()

    fireEvent.keyDown(document.body, { key: "Enter" })
    expect(screen.getByText("2 / 2")).toBeTruthy()
    fireEvent.keyDown(document.body, { key: "Enter", shiftKey: true })
    fireEvent.keyDown(document.body, { key: "Enter", shiftKey: true })
    expect(screen.getByText("2 / 2")).toBeTruthy()
    fireEvent.keyDown(screen.getByLabelText("composer"), { key: "Enter" })
    expect(screen.getByText("2 / 2")).toBeTruthy()

    fireEvent.keyDown(document.body, { key: "Escape" })
    expect(screen.queryByText("2 / 2")).toBeNull()
    expect(registry.has("pi-search")).toBe(false)
    expect(registry.has("pi-search-current")).toBe(false)
  })
})

describe("PiTranscript tool images and reads", () => {
  const HASH = "a".repeat(64)
  const call = (id: string, name: string, args: Record<string, unknown>): AgentMessage => ({ role: "assistant", content: [{ type: "toolCall", id, name, arguments: args }], provider: "anthropic", model: "claude", stopReason: "toolUse", timestamp: 2 })
  const result = (id: string, name: string, content: unknown[]): AgentMessage => ({ role: "toolResult", toolCallId: id, toolName: name, content, isError: false, timestamp: 3 } as AgentMessage)
  const done: AgentMessage = { role: "assistant", content: [{ type: "text", text: "Done" }], provider: "anthropic", model: "claude", stopReason: "stop", timestamp: 4 }

  it("shows a settled tool's image as an attachment outside the fold and opens it in the lightbox", () => {
    const messages: AgentMessage[] = [
      { role: "user", content: "Screenshot it", timestamp: 1 },
      call("t1", "screenshot", {}),
      result("t1", "screenshot", [{ type: "text", text: "ok" }, { type: "image", mimeType: "image/png", hash: HASH }]),
      done,
    ]
    render(<PiTranscript transcript={transcriptOf(messages)} fileLinks={fileLinks} />)

    const thumb = screen.getByRole("img", { name: `screenshot-${HASH.slice(0, 8)}.png` })
    expect(thumb.getAttribute("src")).toMatch(new RegExp(`/pi/media/${HASH}/thumb$`))
    // The fold is closed, the image is not inside it
    expect(screen.getByRole("button", { name: /Process details/ }).getAttribute("aria-expanded")).not.toBe("true")
    fireEvent.click(screen.getByRole("button", { name: `screenshot-${HASH.slice(0, 8)}.png` }))
    expect(screen.getByTestId("lightbox").textContent).toMatch(new RegExp(`/pi/media/${HASH}$`))
  })

  it("shows an inline image, one that pi-host could not store, from its data URL", () => {
    const messages: AgentMessage[] = [
      { role: "user", content: "Plot", timestamp: 1 },
      call("t1", "plot", {}),
      result("t1", "plot", [{ type: "image", mimeType: "image/png", data: "QUJD" }]),
      done,
    ]
    render(<PiTranscript transcript={transcriptOf(messages)} fileLinks={fileLinks} />)
    expect(screen.getByRole("img", { name: "plot-1.png" }).getAttribute("src")).toBe("data:image/png;base64,QUJD")
  })

  it("shows a live tool's image from its running result", () => {
    const messages: AgentMessage[] = [{ role: "user", content: "Look", timestamp: 1 }, call("t1", "read", { path: "a.png" })]
    const runs = { t1: { running: true, isError: false, result: { content: [{ type: "image" as const, mimeType: "image/png", hash: HASH }] } } }
    render(<PiTranscript transcript={transcriptOf(messages, { running: true, runs })} fileLinks={fileLinks} />)
    expect(screen.getByRole("img", { name: `read-${HASH.slice(0, 8)}.png` })).toBeTruthy()
  })
})

describe("PiTranscript user images", () => {
  const reply: AgentMessage = { role: "assistant", content: [{ type: "text", text: "Seen" }], provider: "anthropic", model: "claude", stopReason: "stop", timestamp: 2 }

  it("shows a user message's image block as a chat attachment", () => {
    const content = [{ type: "text" as const, text: "Look" }, { type: "image" as const, mimeType: "image/png", data: "QUJD" }]
    render(<PiTranscript transcript={transcriptOf([{ role: "user", content, timestamp: 1 }, reply])} fileLinks={fileLinks} />)
    expect(screen.getByRole("img", { name: "image-1.png" }).getAttribute("src")).toBe("data:image/png;base64,QUJD")
  })

  it("shows the image of an optimistic prompt", () => {
    const optimistic: AgentMessage = { role: "user", content: [{ type: "text", text: "Look" }, { type: "image", mimeType: "image/png", data: "QUJD" }], timestamp: 1 }
    render(<PiTranscript transcript={transcriptOf([], { optimistic: optimistic as never })} fileLinks={fileLinks} />)
    expect(screen.getByRole("img", { name: "image-1.png" })).toBeTruthy()
  })
})

describe("PiTranscript pruned context", () => {
  const summary = (refs: { shortId: string; toolCallId: string }[], text: string): AgentMessage => ({
    role: "custom", customType: "context-prune-summary", display: false, timestamp: 4,
    content: `<context-prune-summary>\n[pruned ${refs[0].shortId}]\n${text}\n</context-prune-summary>`,
    details: { toolCallRefs: refs },
  } as AgentMessage)
  const messages: AgentMessage[] = [
    { role: "user", content: "Prompt", timestamp: 0 },
    { role: "assistant", content: [{ type: "toolCall", id: "c1", name: "bash", arguments: { command: "echo pruned-call" } }], provider: "anthropic", model: "claude", stopReason: "toolUse", timestamp: 1 } as AgentMessage,
    { role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "pruned-call" }], isError: false, timestamp: 2 } as AgentMessage,
    { role: "assistant", content: [{ type: "toolCall", id: "c2", name: "bash", arguments: { command: "echo kept-call" } }], provider: "anthropic", model: "claude", stopReason: "toolUse", timestamp: 3 } as AgentMessage,
    { role: "toolResult", toolCallId: "c2", toolName: "bash", content: [{ type: "text", text: "kept-call" }], isError: false, timestamp: 3 } as AgentMessage,
    summary([{ shortId: "t1", toolCallId: "c1" }], "Kept fact"),
    { role: "assistant", content: [{ type: "text", text: "Done" }], provider: "anthropic", model: "claude", stopReason: "stop", timestamp: 5 },
  ]

  it("hides a pruned call, shows its summary where the prune ran, and brings the call back boxed while the summary is open", () => {
    render(<PiTranscript transcript={transcriptOf(messages)} fileLinks={fileLinks} />)
    // Only the call the agent still sees is counted
    expect(screen.getByText(/Process details/).textContent).toMatch(/1 tool call$/)
    const toggle = screen.getByRole("button", { name: /Pruned context · 1 tool call/ })
    expect(screen.queryByText("Kept fact")).toBeNull()

    fireEvent.click(toggle)
    expect(screen.getByText("Kept fact")).toBeTruthy()
    expect(screen.getByText("pruned")).toBeTruthy()
    expect(screen.getByText(/echo pruned-call/)).toBeTruthy()

    fireEvent.click(toggle)
    expect(screen.queryByText("pruned")).toBeNull()
  })

  it("leaves no Process details for pruned activity: its thinking and the context_prune call hide with it", () => {
    const pruneOnly: AgentMessage[] = [
      { role: "user", content: "Prompt", timestamp: 0 },
      { role: "assistant", content: [{ type: "thinking", thinking: "plan the call" }, { type: "toolCall", id: "c1", name: "bash", arguments: { command: "x".repeat(4000) } }], provider: "anthropic", model: "claude", stopReason: "toolUse", timestamp: 1 } as AgentMessage,
      { role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "y".repeat(4000) }], isError: false, timestamp: 2 } as AgentMessage,
      { role: "assistant", content: [{ type: "toolCall", id: "p1", name: "context_prune", arguments: {} }], provider: "anthropic", model: "claude", stopReason: "toolUse", timestamp: 3 } as AgentMessage,
      { role: "toolResult", toolCallId: "p1", toolName: "context_prune", content: [{ type: "text", text: "Pruned t1" }], isError: false, timestamp: 3 } as AgentMessage,
      summary([{ shortId: "t1", toolCallId: "c1" }], "Kept fact"),
      { role: "assistant", content: [{ type: "text", text: "Done" }], provider: "anthropic", model: "claude", stopReason: "stop", timestamp: 5 },
    ]
    render(<PiTranscript transcript={transcriptOf(pruneOnly)} fileLinks={fileLinks} />)
    expect(screen.queryByText(/Process details/)).toBeNull()
    // 8k characters of call and result, at 4 per token, down to the summary and the stubs left behind
    const toggle = screen.getByRole("button", { name: /Pruned context · 1 tool call · 2(\.\d+)?k → \d+ tok/ })

    fireEvent.click(toggle)
    expect(screen.getByText(/Process details/)).toBeTruthy()
    expect(screen.getByRole("button", { name: /Thinking/ })).toBeTruthy()

    fireEvent.click(toggle)
    expect(screen.queryByText(/Process details/)).toBeNull()
  })

  it("hides a pruned message's thinking even when its text comes in between, and keeps the text", () => {
    const messages: AgentMessage[] = [
      { role: "user", content: "Prompt", timestamp: 0 },
      { role: "assistant", content: [{ type: "thinking", thinking: "weigh it" }, { type: "text", text: "Checking the file:" }, { type: "toolCall", id: "c1", name: "bash", arguments: { command: "ls" } }], provider: "anthropic", model: "claude", stopReason: "toolUse", timestamp: 1 } as AgentMessage,
      { role: "toolResult", toolCallId: "c1", toolName: "bash", content: [{ type: "text", text: "ok" }], isError: false, timestamp: 2 } as AgentMessage,
      summary([{ shortId: "t1", toolCallId: "c1" }], "Kept fact"),
      { role: "assistant", content: [{ type: "text", text: "Done" }], provider: "anthropic", model: "claude", stopReason: "stop", timestamp: 5 },
    ]
    render(<PiTranscript transcript={transcriptOf(messages)} fileLinks={fileLinks} />)
    expect(screen.getByText("Checking the file:")).toBeTruthy()
    expect(screen.queryByRole("button", { name: /Thinking/ })).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: /Pruned context/ }))
    expect(screen.getByRole("button", { name: /Thinking/ })).toBeTruthy()
  })
})

describe("cleanSummary", () => {
  it("drops the wrapper, the range header and an older summary's refs footer", async () => {
    const { cleanSummary } = await import("../PrunedContext")
    expect(cleanSummary("<context-prune-summary>\n[pruned t1–t3]\nFact\n</context-prune-summary>")).toBe("Fact")
    expect(cleanSummary("Fact\n\n---\n**Summarized tool refs**: `t1`")).toBe("Fact")
  })
})

describe("PiTranscript folded context", () => {
  const fold = (id: string, kind: "qa" | "epoch", title: string, fromTs: number, toTs: number, children: string[] = []): AgentMessage => ({
    role: "custom", customType: "context-fold", display: false, timestamp: 100,
    content: `<context-fold id="${id}">`,
    details: { id, kind, title, summary: `${title} summary`, ledger: [{ id: `L-${id}`, text: `${title} decision` }], supersedes: [], fromTs, toTs, children, beforeChars: 4000, afterChars: 400 },
  } as AgentMessage)
  // Six turns: f1 folds 0–1, f2 folds 2–3, the epoch f3 holds both
  const messages = [...history(6), fold("f1", "qa", "Canvas brainstorm", 0, 10), fold("f2", "qa", "Canvas UI", 20, 30), fold("f3", "epoch", "First canvas iteration", 0, 30, ["f1", "f2"])]
  const shown = (text: string) => screen.queryAllByText(text).length > 0

  it("hides folded turns behind one row per top-level fold and opens them level by level", () => {
    render(<PiTranscript transcript={transcriptOf(messages)} fileLinks={fileLinks} />)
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
    expect(shown("Prompt 2")).toBe(false)

    // Closing the epoch hides everything below it again
    fireEvent.click(screen.getByRole("button", { name: /Folded · First canvas iteration/ }))
    expect(shown("Prompt 0")).toBe(false)
    expect(screen.queryByRole("button", { name: /Canvas brainstorm/ })).toBeNull()
  })

  it("ignores a fold whose turns are not on this branch", () => {
    render(<PiTranscript transcript={transcriptOf([...history(3), fold("f9", "qa", "Elsewhere", 500, 510)])} fileLinks={fileLinks} />)
    expect(screen.queryByRole("button", { name: /Elsewhere/ })).toBeNull()
    expect(shown("Prompt 0")).toBe(true)
  })

  it("reads every fold of one batched message, and a later fold with the same id replaces the earlier one", () => {
    const details = (message: AgentMessage) => (message as unknown as { details: unknown }).details
    const batch = { ...fold("f1", "qa", "x", 0, 0), details: { folds: [details(fold("f1", "qa", "Old title", 0, 10)), details(fold("f2", "qa", "Canvas UI", 20, 30))] } } as AgentMessage
    render(<PiTranscript transcript={transcriptOf([...history(6), batch, fold("f1", "qa", "New title", 0, 10)])} fileLinks={fileLinks} />)
    expect(screen.getByRole("button", { name: /Folded · New title/ })).toBeTruthy()
    expect(screen.queryByRole("button", { name: /Old title/ })).toBeNull()
    expect(screen.getByRole("button", { name: /Folded · Canvas UI/ })).toBeTruthy()
    expect(shown("Prompt 3")).toBe(false)
  })
})
