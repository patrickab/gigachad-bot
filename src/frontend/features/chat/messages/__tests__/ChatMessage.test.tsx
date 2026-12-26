// An answer's reasoning: folded out of the text however many blocks it has, mounted only while open. Its texts still count as one.
// And a message's files: an attachment opens with the message's index, a stored file that is gone is named as missing.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { Attachment, SandboxOutputRecord } from "@/lib/domain/types"
import { AssistantMessageContent, ChatMessage } from "../ChatMessage"
import { SandboxOutputElement } from "../SandboxOutputElement"
import "@/components/content/markdown/MarkdownRenderer" // drawn at once, not loaded on use

vi.mock("@/components/content/PlotElement", () => ({ PlotElement: () => null }))

const TWO_ROUNDS = "<thought>\nplan the search\n\nthen search\n</thought>Let me look.<thought>\nread the results\n</thought>It is 42."
const folds = () => screen.getAllByRole("button", { name: "Reasoning" })

describe("reasoning of an answer", () => {
  it("folds every block where it was written and shows only the answer's text", () => {
    const { container } = render(<AssistantMessageContent content={TWO_ROUNDS} />)
    expect(container.textContent).toBe("ReasoningLet me look.ReasoningIt is 42.")
  })

  it("copies only the answer's text", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal("navigator", { clipboard: { writeText } })
    render(<ChatMessage role="assistant" content={TWO_ROUNDS} index={1} />)
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Copy message" })) })
    expect(writeText).toHaveBeenCalledWith("Let me look.\n\nIt is 42.")
    vi.unstubAllGlobals()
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

describe("files of a message", () => {
  const image: Attachment = { name: "img-01.png", mime: "image/png", url: "http://backend/api/assets/attachment/chat/c1/img-01.png", active: true }
  const output: SandboxOutputRecord = {
    display_id: null,
    title: null,
    text: null,
    mime_bundle: { "image/png": { asset_path: "sandbox/run/curve.png", size_bytes: 10 } as SandboxOutputRecord["mime_bundle"][string] },
  }

  it("opens a question's attachment with the message's index", () => {
    const notes = { name: "notes.md", mime: "text/markdown", url: "", content: "x", active: true }
    const onAttachmentClick = vi.fn()
    render(<ChatMessage role="user" content="Question 2" index={4} attachments={[notes]} onAttachmentClick={onAttachmentClick} />)
    fireEvent.click(screen.getByRole("button", { name: /notes\.md/ }))
    expect(onAttachmentClick).toHaveBeenCalledWith(4, notes)
  })

  it("names a missing image attachment and keeps the message", () => {
    render(<ChatMessage role="user" content="What does this show?" attachments={[image]} index={0} />)
    expect(screen.queryByText("File missing")).toBeNull()

    fireEvent.error(screen.getByAltText("img-01.png"))

    expect(screen.getByText("File missing")).toBeInTheDocument()
    expect(screen.getByText("img-01.png")).toBeInTheDocument()
    expect(screen.getByText("What does this show?")).toBeInTheDocument()
  })

  it("names a missing sandbox output image and keeps what surrounds it", () => {
    render(<div>Loss curve<SandboxOutputElement output={output} /></div>)

    fireEvent.error(screen.getByRole("img"))

    expect(screen.getByText("File missing")).toBeInTheDocument()
    expect(screen.getByText("curve.png")).toBeInTheDocument()
    expect(screen.getByText("Loss curve")).toBeInTheDocument()
  })
})
