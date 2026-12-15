// The swimlanes: grouping by role, running lanes reaching `at`, agent windows on click, dates on multi-day axes and the gate lane.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { INSIGHTS_SAMPLE_WAVE } from "@/lib/domain/__tests__/insightsSample"
import type { GateLane } from "@/lib/domain/factoryInsights"
import { InsightSwimlanes } from "../InsightSwimlanes"

afterEach(cleanup)

const { lanes, at } = INSIGHTS_SAMPLE_WAVE

describe("InsightSwimlanes", () => {
  it("groups lanes by role in order of first appearance", () => {
    const { container } = render(<InsightSwimlanes lanes={lanes} gateLanes={[]} now={at} openAgentWindow={null} />)

    const roles = [...container.querySelectorAll("figure > div > span.text-ink-faint")].map((role) => role.textContent)
    expect(roles).toEqual(["coder", "scout", "reviewer"])
  })

  it("ends a running lane at now", () => {
    render(<InsightSwimlanes lanes={lanes} gateLanes={[]} now={at} openAgentWindow={null} />)

    expect(screen.getByTitle(/^round 1: .* to now, running/)).toBeTruthy()
  })

  it("opens the agent window of a clicked lane", () => {
    const openAgentWindow = vi.fn()
    render(<InsightSwimlanes lanes={lanes} gateLanes={[]} now={at} openAgentWindow={openAgentWindow} />)

    fireEvent.click(screen.getByRole("button", { name: /^Open parser:/ }))

    expect(openAgentWindow).toHaveBeenCalledWith("coder:c0ffee01")
  })

  it("adds the date to times when the axis spans more than a day", () => {
    const multiDay = [{ ...lanes[0], ended: "2025-06-03T10:00:00.000Z" }]
    render(<InsightSwimlanes lanes={multiDay} gateLanes={[]} now={at} openAgentWindow={null} />)

    expect(screen.getByTitle(/^parser: Jun \d+ /)).toBeTruthy()
  })

  it("draws gate runs as their own lane on the agents' time axis, a running gate ending at now", () => {
    // The agents span 10:00 to now (12:00): a gate from 10:30 to 11:00 sits at 25%..50%, one running since 11:30 at 75%..100%.
    const gateLanes: GateLane[] = [
      { kind: "task", task: "coder:c0ffee01", queued: null, started: "2025-06-01T10:30:00.000Z", ended: "2025-06-01T11:00:00.000Z", passed: true, steps: [] },
      { kind: "landing", task: null, queued: null, started: "2025-06-01T11:30:00.000Z", ended: null, passed: null, steps: [] },
    ]
    const { container } = render(<InsightSwimlanes lanes={lanes} gateLanes={gateLanes} now={at} openAgentWindow={null} />)

    const gateBars = [...container.querySelectorAll<HTMLElement>('[data-chart="gate"]')]
    expect(gateBars.map((bar) => [bar.style.left, bar.style.width])).toEqual([["25%", "25%"], ["75%", "25%"]])
    expect(gateBars[0].parentElement).toBe(gateBars[1].parentElement)
    expect(gateBars[1].getAttribute("title")).toMatch(/to now, running$/)
  })
})
