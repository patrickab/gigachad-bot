// Tests of the Decide inbox's rows: collapsed by default, expanding to the ask, and the one-click option sending `tasks.message`.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"

const api = vi.hoisted(() => ({ callFactory: vi.fn(async () => ({})) }))
vi.mock("@/lib/backend/api", () => ({ ...api, ApiError: class extends Error {} }))

import { DecideInbox } from "../DecideInbox"
import type { DecisionItem } from "../decideInbox"
import type { BrainstormData } from "../useBrainstorm"

const BRAINSTORM: BrainstormData = { brainstorm: null, readError: null, add: vi.fn(), edit: vi.fn(), purge: vi.fn() }
const QUESTION: DecisionItem = {
  kind: "coderQuestion", id: "task:t1", taskId: "t1", title: "Which branch?", context: "fast lane", at: new Date().toISOString(),
  text: "Which branch?\n\n(a) main (b) dev",
}

function Inbox({ expandedId }: { expandedId: string | null }) {
  return <DecideInbox items={[QUESTION]} brainstorm={BRAINSTORM} expandedId={expandedId} onToggle={vi.fn()} onOpenPlan={vi.fn()} />
}

afterEach(() => {
  cleanup()
  api.callFactory.mockClear()
})

describe("DecideInbox", () => {
  it("shows a collapsed row, and once expanded sends a chosen option with the draft as the task's answer", async () => {
    const { rerender } = render(<Inbox expandedId={null} />)
    const row = screen.getByRole("button", { name: /Which branch\?/ })
    expect(row).toHaveAttribute("aria-expanded", "false")
    expect(row).toHaveTextContent("fast lane")
    expect(screen.getByRole("img", { name: "coder question" })).toBeInTheDocument()
    expect(screen.queryByRole("textbox", { name: "Answer" })).toBeNull()

    rerender(<Inbox expandedId="task:t1" />)
    fireEvent.change(screen.getByRole("textbox", { name: "Answer" }), { target: { value: "  keep it short " } })
    fireEvent.click(screen.getByRole("button", { name: "(b)" }))
    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("tasks.message", { id: "t1", text: "(b) keep it short" }))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Answer" })).toHaveValue(""))
  })
})
