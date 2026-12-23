import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import "../FactoryNotices"
import { renderCustomMessageItem } from "./customMessageItem"
import type { CustomMessage } from "../types"

const callFactory = vi.hoisted(() => vi.fn())
vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  callFactory,
}))

const showCard = (card: Record<string, unknown>) =>
  render(<>{renderCustomMessageItem({ role: "custom", customType: "factory-notice", content: `factory: ${card.title}`, display: true, timestamp: 0, details: { key: `wave:${card.id}`, card } } as CustomMessage, () => <p>raw text</p>)}</>)

const QUESTION_CARD = { v: 1, kind: "wave", tone: "attention", title: "the orchestrator asks", id: "abcd1234", text: "Which route?", rows: [{ label: "next", text: "waves.message" }] }

const show = (content: string) =>
  render(<>{renderCustomMessageItem({ role: "custom", customType: "factory-notice", content, display: true, timestamp: 0 } as CustomMessage, () => <p>raw text</p>)}</>)

describe("factory notices", () => {
  it("shows the first line, the rest only when opened", () => {
    show("factory: wave board/w4 was rejected\nwave 2a9081c8  rejected\n  major  a.ts:1  broken")
    const row = screen.getByRole("button", { name: "wave board/w4 was rejected" })
    expect(screen.queryByText(/major/)).toBeNull()
    fireEvent.click(row)
    expect(screen.getByText(/major a\.ts:1 broken/)).toBeTruthy()
  })

  it("keeps a one-line notice as one line and an empty one as its text", () => {
    show("factory: wave x was merged")
    expect(screen.getByText("wave x was merged")).toBeTruthy()
    expect(screen.queryByRole("button")).toBeNull()
    show("")
    expect(screen.getByText("raw text")).toBeTruthy()
  })

  it("shows an orchestrator question open, in the warning ink", () => {
    const title = "the orchestrator of wave ui/2 asks: answer it with waves.message"
    const card = { v: 1, kind: "wave", tone: "attention", title, tag: "ui/2", id: "2a9081c8", text: "Should the **row** be shown?", rows: [{ label: "next", text: "waves.message" }] }
    render(<>{renderCustomMessageItem({ role: "custom", customType: "factory-notice", content: `factory: ${title}`, display: true, timestamp: 0, details: { key: "wave:2a9081c8:question", card } } as CustomMessage, () => <p>raw text</p>)}</>)
    expect(screen.getByText(title).closest(".text-warning")).toBeTruthy()
    expect(screen.getByText(/Should the/)).toBeTruthy()
    expect(screen.getByText("next")).toBeTruthy()
    expect(screen.getByText("waves.message")).toBeTruthy()
  })

  describe("answering the orchestrator", () => {
    beforeEach(() => callFactory.mockReset())

    const answer = (text: string) => {
      fireEvent.click(screen.getByRole("button", { name: "Answer the orchestrator" }))
      const input = screen.getByRole("textbox", { name: "Answer" })
      fireEvent.change(input, { target: { value: text } })
      fireEvent.keyDown(input, { key: "Enter" })
    }

    it("sends waves.message and shows the answer", async () => {
      callFactory.mockResolvedValueOnce({})
      showCard(QUESTION_CARD)
      answer("use the old route")
      expect(await screen.findByText("answered: use the old route")).toBeTruthy()
      expect(callFactory).toHaveBeenCalledWith("waves.message", { id: "abcd1234", text: "use the old route" })
      expect(screen.queryByRole("textbox", { name: "Answer" })).toBeNull()
    })

    it("keeps the text and shows the error when sending fails", async () => {
      callFactory.mockRejectedValueOnce(new Error("wave abcd1234 is merged"))
      showCard(QUESTION_CARD)
      answer("use the old route")
      expect(await screen.findByText("wave abcd1234 is merged")).toBeTruthy()
      expect((screen.getByRole("textbox", { name: "Answer" }) as HTMLInputElement).value).toBe("use the old route")
    })

    it("offers no answer on another wave card", () => {
      showCard({ v: 1, kind: "wave", tone: "quiet", title: "wave ui/2 was merged", id: "abcd1234", rows: [{ label: "state", text: "merged" }] })
      expect(screen.queryByRole("button", { name: "Answer the orchestrator" })).toBeNull()
    })
  })
})
