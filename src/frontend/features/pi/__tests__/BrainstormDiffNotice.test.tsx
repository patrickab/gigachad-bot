import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import "../BrainstormDiffNotice"
import { renderCustomMessageItem } from "./customMessageItem"
import type { CustomMessage } from "../types"

const show = (details: unknown, content = "question-3 added") =>
  render(<>{renderCustomMessageItem({ role: "custom", customType: "brainstorm-diff", content, display: true, timestamp: 0, details } as CustomMessage, () => <p>raw text</p>)}</>)

describe("brainstorm diff notice", () => {
  it("shows a collapsed card that opens to the rows and text", () => {
    show({ repo: "gigachad-bot", logs: { plan: { from_seq: 2, to_seq: 4 }, question: { from_seq: 3, to_seq: 5 } } })
    const card = screen.getByRole("button", { name: "Received: question, plan" })
    expect(screen.queryByText("question-3 added")).toBeNull()
    fireEvent.click(card)
    expect(screen.getByText("seq 3 → 5")).toBeTruthy()
    expect(screen.getByText("seq 2 → 4")).toBeTruthy()
    expect(screen.getByText("question-3 added")).toBeTruthy()
  })

  it.each([
    undefined,
    { repo: 1, logs: {} },
    { repo: "r", logs: {} },
    { repo: "r", logs: { nonsense: { from_seq: 1, to_seq: 2 }, idea: { from_seq: "1", to_seq: 2 } } },
  ])("falls back for malformed details %#", (details) => {
    show(details)
    expect(screen.getByText("raw text")).toBeTruthy()
    expect(screen.queryByRole("button")).toBeNull()
  })
})
