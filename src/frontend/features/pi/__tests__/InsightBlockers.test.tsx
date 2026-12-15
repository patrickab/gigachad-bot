// The blocker views over small fixtures: not-recorded figures, raw unknown kinds, the tool disclosure and agent windows.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import type { ErrorLog, ProviderEventKind, RoleWaiting, ToolFailures } from "agent-factory/answers"
import { BlockerViews, ErrorLogView } from "../InsightBlockers"

afterEach(cleanup)

const TOOL_NAMES = ["bash", "edit", "read", "write", "grep", "find", "ls"]

describe("BlockerViews", () => {
  it("reads a null waiting share and no tool-failure log as not recorded", () => {
    const waiting: RoleWaiting = { waitingMs: 0, wallMs: 0, share: null, top: [] }
    render(<BlockerViews failures={null} waiting={{ coder: waiting }} openAgentWindow={null} />)

    expect(screen.getAllByText("not recorded")).toHaveLength(2)
    expect(document.querySelector('[data-chart="bar"]')).toBeNull()
  })

  it("shows five tools until the disclosure opens", () => {
    const failures: ToolFailures[] = TOOL_NAMES.map((tool, index) => ({ tool, failures: 10 - index, byRole: { coder: 10 - index } }))
    render(<BlockerViews failures={failures} waiting={{}} openAgentWindow={null} />)
    const table = screen.getByRole("table", { name: "Failed calls" })
    const toolRowCount = () => within(table).getAllByRole("row").length - 1

    expect(toolRowCount()).toBe(5)
    fireEvent.click(screen.getByRole("button", { expanded: false }))
    expect(toolRowCount()).toBe(TOOL_NAMES.length)
  })

  it("opens a top waiting agent's window", () => {
    const openAgentWindow = vi.fn()
    const waiting: RoleWaiting = {
      waitingMs: 60_000, wallMs: 120_000, share: 0.5,
      top: [{ agent: "coder:task0001", name: "parser", wave: "w1", tag: "t/w1", waitingMs: 60_000, share: 0.5 }],
    }
    render(<BlockerViews failures={[]} waiting={{ coder: waiting }} openAgentWindow={openAgentWindow} />)

    fireEvent.click(screen.getByRole("button", { name: /parser/ }))
    expect(openAgentWindow).toHaveBeenCalledWith("coder:task0001")
  })
})

describe("ErrorLogView", () => {
  it("reads a null error log as not recorded", () => {
    render(<ErrorLogView errors={null} openAgentWindow={null} />)

    expect(screen.getByText("not recorded")).toBeTruthy()
  })

  it("shows an unknown kind by its raw name and opens an event's agent", () => {
    const openAgentWindow = vi.fn()
    const unknownKind = "quota_exceeded" as ProviderEventKind
    const errors: ErrorLog = {
      byKind: { [unknownKind]: 1 },
      byProvider: { anthropic: 1 },
      incidents: 0,
      rows: [{
        at: "2025-01-01T12:00:00.000Z", agent: "coder:task0001", role: "coder", wave: "w1", model: "opus", provider: "anthropic",
        kind: unknownKind, message: "quota", latencyMs: null,
      }],
    }
    render(<ErrorLogView errors={errors} openAgentWindow={openAgentWindow} />)

    expect(screen.getAllByText(/quota_exceeded/).length).toBeGreaterThan(0)
    fireEvent.click(screen.getByRole("button", { name: "coder:task0001" }))
    expect(openAgentWindow).toHaveBeenCalledWith("coder:task0001")
  })
})
