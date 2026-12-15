// The swimlanes: grouping by role, lanes placed by ms since the wave began, an unknown end, agent windows on click,
// and the gate lane the answer does not record.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { InsightLane } from "agent-factory/answers"
import { InsightSwimlanes } from "../InsightSwimlanes"

afterEach(cleanup)

const LANES: InsightLane[] = [
  { agent: "coder:a", role: "coder", name: "parser", startMs: 0, endMs: 300_000 },
  { agent: "scout:s", role: "scout", name: "where", startMs: 100_000, endMs: null },
  { agent: "coder:b", role: "coder", name: "printer", startMs: 300_000, endMs: 600_000 },
  { agent: "reviewer:w", role: "reviewer", name: "reviewer", startMs: 450_000, endMs: 600_000 },
]

describe("InsightSwimlanes", () => {
  it("groups lanes by role in order of first appearance", () => {
    const { container } = render(<InsightSwimlanes lanes={LANES} openAgentWindow={null} />)

    const roles = [...container.querySelectorAll("figure > div > span.text-ink-faint:first-child")].map((role) => role.textContent)
    expect(roles).toEqual(["coder", "scout", "reviewer"])
  })

  it("places lanes on an axis from the wave's start to the latest end, figures their length", () => {
    const { container } = render(<InsightSwimlanes lanes={LANES} openAgentWindow={null} />)

    const bars = [...container.querySelectorAll<HTMLElement>('[data-chart="lane"]')]
    expect(bars.map((bar) => [bar.style.left, bar.style.width])).toEqual([["0%", "50%"], ["50%", "50%"], ["16.666666666666664%", "0%"], ["75%", "25%"]])
    expect(screen.getByTitle(/^printer: /).textContent).toContain("5m")
  })

  it("reads a lane without an end as unknown", () => {
    render(<InsightSwimlanes lanes={LANES} openAgentWindow={null} />)

    expect(screen.getByTitle(/^where: .* end unknown, unknown$/).textContent).toContain("unknown")
  })

  it("opens the agent window of a clicked lane", () => {
    const openAgentWindow = vi.fn()
    render(<InsightSwimlanes lanes={LANES} openAgentWindow={openAgentWindow} />)

    fireEvent.click(screen.getByRole("button", { name: /^Open parser:/ }))

    expect(openAgentWindow).toHaveBeenCalledWith("coder:a")
  })

  it("shows the gate runs as not recorded", () => {
    render(<InsightSwimlanes lanes={LANES} openAgentWindow={null} />)

    expect(screen.getByText("gate runs").nextElementSibling?.textContent).toBe("not recorded")
  })
})
