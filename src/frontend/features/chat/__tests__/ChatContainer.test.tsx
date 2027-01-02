// The chat column with stubbed messages: following the end, jumps to a question, keys, pairs' open state;
// and what it records of an opened chat and a sent message (the real `@/lib/perf`).
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { composerEditor, sendText } from "@/components/ui/__tests__/composerDriver"
import { sendPageRecords } from "@/lib/client"
import type { Message } from "@/lib/domain/types"
import { cancelInteraction, startInteraction, startPageRecording } from "@/lib/perf"
import { ChatContainer } from "../ChatContainer"

vi.mock("@/lib/client/api/perf", () => ({ sendPageRecords: vi.fn(async () => {}) }))
vi.mock("@/features/chat/useEnabledTools", () => ({ useEnabledTools: () => ({ enabledTools: [], toggleTool: () => {} }) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/SettingsContext")>(),
  useSettings: () => ({ ocrModel: "" }),
  useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }),
}))
vi.mock("@/features/chat/messages/ChatMessage", () => ({
  AssistantMessageContent: ({ content }: { content: string }) => <div>{content}</div>,
  ChatMessage: ({ role, content, index, laterTurnsOf }: { role: string; content: string; index: number; laterTurnsOf?: (index: number) => number }) => <div data-chat-text={`${index}:${role}`} data-later-turns={laterTurnsOf?.(index)}>{content}</div>,
}))
// Not shown here, and most of what this file would import
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: () => null }))
// The top bar's slot is not mounted here: the toggle renders in place
vi.mock("@/features/conversation/WideModeToggle", () => ({
  WideModeToggle: ({ wide, onToggle }: { wide: boolean; onToggle: () => void }) => <button type="button" onClick={onToggle}>{wide ? "Exit wide mode" : "Enter wide mode"}</button>,
}))
const GREETING = vi.hoisted(() => "What's on your mind?")

// jsdom lays nothing out: size the composer (the element holding the greeting) and the column so the empty state can center
vi.mock("@/hooks/useElementSize", () => ({
  useElementSize: (element: HTMLElement | null) => ({ width: 800, height: !element ? 0 : element.firstElementChild?.textContent === GREETING ? 100 : 600 }),
}))

function pairsOf(count: number, answerTail = ""): Message[] {
  return Array.from({ length: count }, (_, index) => [
    { role: "user" as const, content: `Question ${index}` },
    { role: "assistant" as const, content: `Answer ${index}${index === count - 1 ? answerTail : ""}` },
  ]).flat()
}

describe("ChatContainer column", () => {
  // jsdom has no layout: content height follows the text, scrollTop is stored as set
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

  type Props = Partial<React.ComponentProps<typeof ChatContainer>> & { messages: Message[] }
  const chat = (props: Props) => <ChatContainer chatId="c1" isStreaming={false} onSend={() => {}} onCancel={() => {}} {...props} />
  const scroller = () => document.querySelector("[data-chat-column]")!.parentElement!
  const isOpen = (question: string) => screen.getByText(question).closest(".gc-turn")?.getAttribute("data-expanded") === "true"

  it("browses from one message's image to the same-named image of another message", () => {
    const messages = pairsOf(3)
    for (const index of [0, 2]) {
      messages[index].attachments = [{ name: "shot.png", mime: "image/png", url: `data:image/png;base64,${index}`, active: true }]
    }
    render(chat({ messages }))

    fireEvent.click(screen.getAllByRole("button", { name: /shot\.png/ })[0])
    fireEvent.keyDown(document.body, { key: "ArrowRight" })

    expect(screen.getByRole("dialog").querySelector("img")?.getAttribute("src")).toBe(messages[2].attachments![0].url)
  })

  it("opens at the newest message and follows a streamed answer", () => {
    const { rerender } = render(chat({ messages: pairsOf(3) }))
    expect(scroller().scrollTop).toBe(scroller().scrollHeight)
    expect(isOpen("Question 2")).toBe(true)

    rerender(chat({ messages: pairsOf(3, " and a streamed tail"), isStreaming: true }))
    expect(screen.getByText("Answer 2 and a streamed tail")).toBeTruthy()
    expect(scroller().scrollTop).toBe(scroller().scrollHeight)
  })

  it("records an opened chat once its history shows, and a sent message with the first output of its answer", async () => {
    const painted = () => act(() => new Promise<void>((resolve) => { requestAnimationFrame(() => setTimeout(resolve, 5)) }))
    startPageRecording()
    cancelInteraction("app_load")
    startInteraction("open_chat", { key: "a.json" })
    const { rerender } = render(chat({ messages: [], historyFile: "a.json", historyLoading: true }))
    await painted()
    rerender(chat({ messages: pairsOf(2), historyFile: "a.json" }))
    await painted()
    sendText(composerEditor(), "Question 2")
    const asked: Message[] = [...pairsOf(2), { role: "user", content: "Question 2" }]
    rerender(chat({ messages: [...asked, { role: "assistant", content: "" }], historyFile: "a.json", isStreaming: true }))
    await painted()
    rerender(chat({ messages: [...asked, { role: "assistant", content: "A" }], historyFile: "a.json", isStreaming: true }))
    await painted()

    vi.spyOn(document, "hidden", "get").mockReturnValue(true)
    document.dispatchEvent(new Event("visibilitychange"))

    const records = vi.mocked(sendPageRecords).mock.calls.flatMap(([sent]) => sent).filter(({ area }) => area === "browser.interaction")
    expect(records.map(({ name, detail }) => [name, detail?.surface, detail?.size])).toEqual([
      ["open_chat.complete", "chat", "1-9"], ["send.own_message", "chat", "1-9"], ["send.first_output", "chat", "1-9"],
    ])
  })

  it("announces a collapsed answer without its reasoning while its preview waits to render", () => {
    vi.stubGlobal("IntersectionObserver", class { observe() {} disconnect() {} })
    try {
      const answer = { role: "assistant" as const, content: "<thought>\nhidden thinking\n</thought>The answer." }
      render(chat({ messages: [{ role: "user", content: "First" }, answer, ...pairsOf(1)] }))
      expect(document.querySelector("[data-preview-pending]")?.textContent).toBe("The answer.")
    } finally {
      vi.stubGlobal("IntersectionObserver", undefined)
    }
  })

  function scrolledDuring(run: () => void): Element[] {
    const scrolled: Element[] = []
    vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(function (this: Element) { scrolled.push(this) })
    run()
    return scrolled
  }

  it("jumps to the revealed question: mounts, opens and scrolls to it", () => {
    const messages = pairsOf(25)
    const scrolled = scrolledDuring(() => {
      const { rerender } = render(chat({ messages, historyFile: "a.json", reveal: { historyFile: null, qaIndex: null, seq: 0 } }))
      rerender(chat({ messages, historyFile: "a.json", reveal: { historyFile: "a.json", qaIndex: 1, seq: 1 } }))
    })
    expect(isOpen("Question 1")).toBe(true)
    expect(scrolled.at(-1)?.contains(screen.getByText("Question 1"))).toBe(true)
  })

  it("steps through a revealed hit's matches across pairs and clears the search", () => {
    const hit = { query: "answer", role: "assistant" as const, ordinal: 0 }
    const messages = pairsOf(3)
    const { rerender } = render(chat({ messages, historyFile: "a.json" }))
    rerender(chat({ messages, historyFile: "a.json", reveal: { historyFile: "a.json", qaIndex: 1, hit, seq: 1 } }))
    const bar = () => screen.queryByRole("group", { name: "Search hits" })
    expect(bar()).toHaveTextContent("2 / 3")

    fireEvent.keyDown(document.body, { key: "Enter" })
    expect(bar()).toHaveTextContent("3 / 3")
    expect(isOpen("Question 2")).toBe(true)
    fireEvent.keyDown(document.body, { key: "Enter" })
    expect(bar()).toHaveTextContent("1 / 3")
    expect(isOpen("Question 0")).toBe(true)
    fireEvent.keyDown(document.body, { key: "Enter", shiftKey: true })
    expect(bar()).toHaveTextContent("3 / 3")

    fireEvent.keyDown(document.body, { key: "Escape" })
    expect(bar()).toBeNull()
  })

  it("jumps to the revealed question once its chat's history has loaded", () => {
    const reveal = { historyFile: "a.json", qaIndex: 1, seq: 1 }
    const scrolled = scrolledDuring(() => {
      const { rerender } = render(chat({ chatId: "new", messages: [], historyFile: "a.json", historyLoading: true, reveal }))
      rerender(chat({ chatId: "c1", messages: pairsOf(25), historyFile: "a.json", reveal }))
    })
    expect(isOpen("Question 1")).toBe(true)
    expect(scrolled.at(-1)?.contains(screen.getByText("Question 1"))).toBe(true)
  })

  it.each([
    ["another history file", "b.json"],
    ["an unsaved chat", null],
  ])("ignores a reveal for another chat in %s, even after later messages", (_, historyFile) => {
    const reveal = { historyFile: "a.json", qaIndex: 3, seq: 1 }
    const scrolled = scrolledDuring(() => {
      const { rerender } = render(chat({ messages: pairsOf(2), historyFile, reveal }))
      rerender(chat({ messages: pairsOf(5), historyFile, reveal }))
    })
    expect(scrolled).toEqual([])
    expect(isOpen("Question 3")).toBe(false)
    expect(isOpen("Question 4")).toBe(true)
    expect(scroller().scrollTop).toBe(scroller().scrollHeight)
  })

  it("drops a reveal whose question its loaded chat does not have, later messages do not fire it", () => {
    const reveal = { historyFile: "a.json", qaIndex: 3, seq: 1 }
    const scrolled = scrolledDuring(() => {
      const { rerender } = render(chat({ messages: pairsOf(2), historyFile: "a.json", reveal }))
      rerender(chat({ messages: pairsOf(5), historyFile: "a.json", reveal }))
    })
    expect(scrolled).toEqual([])
    expect(isOpen("Question 3")).toBe(false)
    expect(scroller().scrollTop).toBe(scroller().scrollHeight)
  })

  it("moves keyboard focus with Ctrl+Up from the composer, Enter collapses the focused pair", () => {
    render(chat({ messages: pairsOf(3) }))
    const composer = screen.getByRole("textbox")
    act(() => { composer.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowUp", ctrlKey: true, bubbles: true, cancelable: true })) })
    expect(screen.getByText("Question 2").closest(".gc-turn")?.hasAttribute("data-focused")).toBe(true)
    act(() => { document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true })) })
    expect(isOpen("Question 2")).toBe(false)
  })

  it("keeps a pair's open state when an earlier pair is deleted", () => {
    const messages = pairsOf(3)
    const { rerender } = render(chat({ messages }))
    fireEvent.click(screen.getByRole("button", { name: "Question 1" }))
    expect(isOpen("Question 1")).toBe(true)

    rerender(chat({ messages: messages.slice(2) }))
    expect(isOpen("Question 1")).toBe(true)
  })
})
