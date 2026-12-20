import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { BtwPanel } from "../BtwPanel"
import type { BtwThread } from "../btw"

vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: ({ content }: { content: string }) => <div>{content}</div> }))

const thread = (over: Partial<BtwThread> = {}): BtwThread => ({ id: "btw-1", question: "why?", answer: "because", status: "done", followUps: [], createdAt: "2026-01-01T00:00:00Z", ...over })

afterEach(cleanup)

describe("BtwPanel", () => {
  const actions = () => ({ followUp: vi.fn(), cancel: vi.fn(), dismiss: vi.fn() })

  it("shows the newest thread, follows up with Enter, closes with Esc and x", () => {
    const a = actions()
    render(<BtwPanel threads={[thread({ id: "old", question: "older q" }), thread({ id: "btw-2", question: "newest q", followUps: [{ question: "and?", answer: "more", status: "done", createdAt: "t" }] })]} actions={a} />)
    expect(screen.getByText("newest q")).toBeTruthy()
    expect(screen.getByText("more")).toBeTruthy()
    const input = screen.getByRole("textbox", { name: "Follow-up" })
    fireEvent.change(input, { target: { value: "next" } })
    fireEvent.keyDown(input, { key: "Enter" })
    expect(a.followUp).toHaveBeenCalledWith("btw-2", "next")
    fireEvent.keyDown(input, { key: "Escape" })
    expect(a.dismiss).toHaveBeenCalledWith("btw-2")
    fireEvent.click(screen.getByRole("button", { name: "Close side question" }))
    expect(a.dismiss).toHaveBeenCalledTimes(2)
    expect(screen.getByText("Earlier (1)")).toBeTruthy()
  })
})
