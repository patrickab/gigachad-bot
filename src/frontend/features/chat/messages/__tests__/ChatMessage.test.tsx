// An answer's reasoning: folded out of the text however many blocks it has, mounted only while open. Its texts still count as one.
import { fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { AssistantMessageContent } from "../ChatMessage"

const TWO_ROUNDS = "<thought>\nplan the search\n\nthen search\n</thought>Let me look.<thought>\nread the results\n</thought>It is 42."
const folds = () => screen.getAllByRole("button", { name: "Reasoning" })

describe("reasoning of an answer", () => {
  it("folds every block where it was written and shows only the answer's text", () => {
    const { container } = render(<AssistantMessageContent content={TWO_ROUNDS} />)
    expect(container.textContent).toBe("ReasoningLet me look.ReasoningIt is 42.")
  })

  it("mounts all of a block's reasoning while its fold is open", () => {
    const { container } = render(<AssistantMessageContent content={TWO_ROUNDS} />)
    fireEvent.click(folds()[0])
    expect(screen.getByText("plan the search")).toBeInTheDocument()
    expect(screen.getByText("then search")).toBeInTheDocument()
    expect(screen.queryByText("read the results")).toBeNull()

    fireEvent.click(folds()[0])
    expect(container.textContent).toBe("ReasoningLet me look.ReasoningIt is 42.")
  })

  it("never shows a tag or reasoning in the text at any point of a stream", () => {
    const { container, rerender } = render(<AssistantMessageContent content="" isStreaming />)
    const shown = "ReasoningLet me look.ReasoningIt is 42."
    for (let length = 1; length <= TWO_ROUNDS.length; length++) {
      rerender(<AssistantMessageContent content={TWO_ROUNDS.slice(0, length)} isStreaming />)
      expect(shown.startsWith(container.textContent ?? "")).toBe(true)
    }
    expect(container.textContent).toBe(shown)
  })

  it("keeps a fold open while its reasoning grows, and folds rounds without text between them into one", () => {
    const { rerender } = render(<AssistantMessageContent content={"<thought>\nfirst"} isStreaming />)
    fireEvent.click(folds()[0])
    rerender(<AssistantMessageContent content={"<thought>\nfirst\n</thought><thought>\nsecond"} isStreaming />)
    expect(folds()).toHaveLength(1)
    expect(screen.getByText("first")).toBeInTheDocument()
    expect(screen.getByText("second")).toBeInTheDocument()
  })
})

describe("headings of an answer with reasoning between its texts", () => {
  const ANSWER = "## Setup\n\n[go](#result)\n<thought>\n## Setup\n</thought>## Setup\n\n## Result"
  afterEach(() => { Reflect.deleteProperty(Element.prototype, "scrollIntoView") })

  it("share one outline and one set of links, without the reasoning's", async () => {
    const jumped: Element[] = []
    Element.prototype.scrollIntoView = vi.fn(function (this: Element) { jumped.push(this) })
    render(<AssistantMessageContent content={ANSWER} />)
    fireEvent.click(folds()[0])
    const [first, , second] = screen.getAllByRole("heading", { name: "Setup" })

    const outline = await screen.findByRole("navigation", { name: "Outline" })
    const entries = [...outline.querySelectorAll("a")]
    expect(entries.map((entry) => entry.getAttribute("href"))).toEqual(["#setup", "#setup-1", "#result"])
    fireEvent.click(entries[0])
    fireEvent.click(entries[1])
    fireEvent.click(screen.getByText("go"))
    expect(jumped).toEqual([first, second, screen.getByRole("heading", { name: "Result" })])
  })
})
