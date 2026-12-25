// The chat column with the real message rendering (`ChatContainer.test.tsx` mocks it): collapsed previews and revealed search
// hits with reasoning, and the question actions, which while a reply streams are the same as in Pi.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen, within } from "@testing-library/react"
import type { Message } from "@/lib/domain/types"
import { ChatContainer, type ChatRevealHit } from "../ChatContainer"

vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
vi.mock("@/features/conversation/composer/ChatInput", () => ({ ChatInput: () => null }))

let scrolledTo: Element[] = []
beforeEach(() => {
  scrolledTo = []
  // jsdom has no layout and no scrolling
  Element.prototype.scrollIntoView = function (this: Element) { scrolledTo.push(this) }
  Element.prototype.scrollTo = () => {}
  Range.prototype.getBoundingClientRect = () => new DOMRect()
})
afterEach(() => {
  for (const [prototype, method] of [[Element.prototype, "scrollIntoView"], [Element.prototype, "scrollTo"], [Range.prototype, "getBoundingClientRect"]] as const) {
    Reflect.deleteProperty(prototype, method)
  }
})

describe("reasoning in the chat column", () => {
  const answerOf = (reasoning: string, text: string) => `<thought>\n${reasoning}\n</thought>${text}`
  const messages: Message[] = [
    { role: "user", content: "Question 0" },
    { role: "assistant", content: `${answerOf("The reasoning weighs a comet.", "A comet it is.")}${answerOf("Check the nebula.", "The comet passes.")}` },
    { role: "user", content: "Question 1" },
    { role: "assistant", content: answerOf("long thinking ".repeat(430), "The other answer.") },
    { role: "user", content: "Question 2" },
    { role: "assistant", content: answerOf("Unrelated thinking.", "The last answer.") },
  ]
  const chat = (seq: number, hit: ChatRevealHit | null) => (
    <ChatContainer chatId="c1" historyFile="a.json" messages={messages} isStreaming={false} onSend={() => {}} onCancel={() => {}}
      reveal={{ historyFile: "a.json", qaIndex: hit ? 0 : null, hit, seq }} />
  )
  const hitOf = (query: string, ordinal: number): ChatRevealHit => ({ query, role: "assistant", ordinal })

  it("previews the answer of a collapsed pair behind long reasoning", () => {
    render(chat(0, null))
    expect(screen.getByText("The other answer.").closest(".gc-turn")).toHaveAttribute("data-expanded", "false")
    expect(screen.queryByText(/long thinking/)).toBeNull()
  })

  it.each([
    ["in the first reasoning", hitOf("comet", 0), "The reasoning weighs a comet."],
    ["in the text after a match in the reasoning", hitOf("comet", 1), "A comet it is."],
    ["in the text after two reasoning blocks", hitOf("comet", 2), "The comet passes."],
    ["in the second reasoning", hitOf("nebula", 0), "Check the nebula."],
    ["of the fold's own label", hitOf("reasoning", 0), "The reasoning weighs a comet."],
  ])("scrolls to a revealed hit %s", (_, hit, text) => {
    const { rerender } = render(chat(0, null))
    rerender(chat(1, hit))
    expect(scrolledTo.at(-1)).toHaveTextContent(text)
    expect(screen.queryByText("Unrelated thinking.")).toBeNull()
  })

  it("opens reasoning the reader closed again for the next hit", () => {
    const { rerender } = render(chat(1, hitOf("comet", 0)))
    fireEvent.click(screen.getAllByRole("button", { name: "Reasoning" })[0])
    expect(screen.queryByText("The reasoning weighs a comet.")).toBeNull()
    rerender(chat(2, hitOf("comet", 0)))
    expect(scrolledTo.at(-1)).toHaveTextContent("The reasoning weighs a comet.")
  })
})

describe("a chat's question actions", () => {
  const messages: Message[] = [
    { role: "user", content: "Question 0" },
    { role: "assistant", content: "Answer 0" },
    { role: "user", content: "Question 1" },
    { role: "assistant", content: "Answer 1" },
  ]
  const chat = (isStreaming: boolean) => (
    <ChatContainer chatId="c1" messages={messages} isStreaming={isStreaming} onSend={() => {}} onCancel={() => {}} onEditPair={() => {}} />
  )
  /** The question actions of every open pair. */
  const questionActions = () => screen.queryAllByRole("group", { name: "Question actions" }).map((group) => within(group).getAllByRole("button").map((button) => button.getAttribute("aria-label")))

  it("offers no edit on any pair while a reply streams, and again once it ends", () => {
    const { rerender } = render(chat(false))
    fireEvent.click(screen.getByRole("button", { name: "Question 0" }))
    const settled = ["Edit message"]
    expect(questionActions()).toEqual([settled, settled])

    rerender(chat(true))
    expect(questionActions()).toEqual([])

    rerender(chat(false))
    expect(questionActions()).toEqual([settled, settled])
  })
})
