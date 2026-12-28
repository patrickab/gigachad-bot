import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import "../FactoryTool"
import { renderToolCall } from "../renderers"
import type { ToolCall, ToolRun } from "../types"

const done = (text: string, isError = false): ToolRun => ({ result: { content: [{ type: "text", text }] }, isError, running: false })
const show = (name: string, args: Record<string, unknown>, run?: ToolRun) =>
  render(<>{renderToolCall({ type: "toolCall", id: "c1", name, arguments: args } as ToolCall, run, () => <p>default row</p>)}</>)
const open = (summary: RegExp) => fireEvent.click(screen.getByRole("button", { name: summary }))

const wave = {
  action: "waves.start",
  repo: ".",
  tag: "board/w4",
  title: "feat(factory): a board with room",
  request: "Check the columns line up",
  tasks: [
    { key: "wave", model: "small", title: "feat(factory): a wave's header", request: "…" },
    { key: "layout", title: "feat(factory): three columns", request: "…", after: ["wave"] },
  ],
}

describe("factory row", () => {
  it("marks a call as running, done or failed for the row's styles", () => {
    const states: [ToolRun, string][] = [[{ isError: false, running: true }, "running"], [done("ok"), "done"], [done("refused", true), "failed"]]
    for (const [run, state] of states) {
      const { unmount } = show("factory", wave, run)
      expect(document.querySelector(".pi-activity-row")!.getAttribute("data-status")).toBe(state)
      unmount()
    }
  })

  it("shows the verb, what the call names and the result's first line collapsed", () => {
    show("factory", wave, done("started · building 0/2\nwave 3f2a91c0"))
    expect(screen.getByText("start wave · board/w4 · 2 tasks")).toBeTruthy()
    expect(screen.getByText("started · building 0/2")).toBeTruthy()
    expect(screen.queryByText("feat(factory): a board with room")).toBeNull()
  })

  it("opens to the title, one line per task, long text and the result behind disclosures", () => {
    show("factory", wave, done("started · building 0/2\nwave 3f2a91c0"))
    open(/start wave/)
    expect(screen.getByText("feat(factory): a board with room")).toBeTruthy()
    const layout = document.querySelector("[data-wave-task='layout']")!
    expect(layout.textContent).toBe("layoutbigfeat(factory)three columnsafter wave")
    expect(document.querySelector("[data-wave-task='wave']")!.textContent).toContain("small")
    expect(screen.queryByText("Check the columns line up")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Reviewer instructions" }))
    expect(screen.getByText("Check the columns line up")).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Result" }))
    expect(screen.getByText(/wave 3f2a91c0/)).toBeTruthy()
    expect(screen.queryByText(/"action"/)).toBeNull()
  })

  it("names a task call by its title and shows an error result's first line", () => {
    show("factory", { action: "tasks.start", repo: ".", title: "fix: a bug", request: "Fix it" }, done("refused: no factory models are set", true))
    expect(screen.getByText("start task · fix: a bug")).toBeTruthy()
    expect(screen.getByText("refused: no factory models are set").className).toContain("text-danger")
    expect(screen.getByText("failed")).toBeTruthy()
  })

  it("draws the card of a brainstorm result instead of the row", () => {
    const details = { card: { v: 1, kind: "brainstorm", tone: "quiet", title: "brainstorm open" } }
    show("factory", { action: "brainstorm.open" }, { ...done("ok"), result: { content: [{ type: "text", text: "ok" }], details } })
    expect(screen.getByText("brainstorm open")).toBeTruthy()
    expect(screen.queryByText("brainstorm.open")).toBeNull()
  })

  it("uses the action name for an unknown action and a short id for a known one", () => {
    show("factory", { action: "waves.add", id: "3f2a91c0deadbeef", tasks: [{ key: "fix", title: "fix" }] }, done("building 5/6"))
    expect(screen.getByText("add tasks · 3f2a91c0 · 1 task")).toBeTruthy()
    show("factory", { action: "things.do" })
    expect(screen.getByText("things.do")).toBeTruthy()
  })

  it("falls back to the default row for a missing action or unreadable tasks", () => {
    show("factory", { repo: "." })
    show("factory", { action: "waves.start", tasks: "two" })
    expect(screen.getAllByText("default row")).toHaveLength(2)
  })

  it("names orchestrator messages and plan reads", () => {
    const id = "2a9081c8d4e5f607"
    show("factory", { action: "waves.message", id, text: "first\nsecond" })
    expect(screen.getByRole("button", { name: /message orchestrator · 2a9081c8/ })).toBeTruthy()
    open(/message orchestrator/)
    expect(screen.getByRole("button", { name: "Message" })).toBeTruthy()
    show("factory", { action: "plans.get", plan: "gigachad-bot/factory-views" })
    expect(screen.getByRole("button", { name: /plan · gigachad-bot\/factory-views/ })).toBeTruthy()
  })
})
