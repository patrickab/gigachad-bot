// The swimlanes: grouping by role, running lanes reaching `at`, agent windows on click and dates on multi-day axes.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { INSIGHTS_SAMPLE_WAVE } from "@/lib/domain/__tests__/insightsSample"
import { InsightSwimlanes } from "../InsightSwimlanes"

afterEach(cleanup)

const { lanes, at } = INSIGHTS_SAMPLE_WAVE

describe("InsightSwimlanes", () => {
  it("groups lanes by role in order of first appearance", () => {
    const { container } = render(<InsightSwimlanes lanes={lanes} now={at} openAgentWindow={null} />)

    const roles = [...container.querySelectorAll("figure > div > span.text-ink-faint")].map((role) => role.textContent)
    expect(roles).toEqual(["coder", "scout", "reviewer"])
  })

  it("ends a running lane at now", () => {
    render(<InsightSwimlanes lanes={lanes} now={at} openAgentWindow={null} />)

    expect(screen.getByTitle(/^round 1: .* to now, running/)).toBeTruthy()
  })

  it("opens the agent window of a clicked lane", () => {
    const openAgentWindow = vi.fn()
    render(<InsightSwimlanes lanes={lanes} now={at} openAgentWindow={openAgentWindow} />)

    fireEvent.click(screen.getByRole("button", { name: /^Open parser:/ }))

    expect(openAgentWindow).toHaveBeenCalledWith("coder:c0ffee01")
  })

  it("adds the date to times when the axis spans more than a day", () => {
    const multiDay = [{ ...lanes[0], ended: "2025-06-03T10:00:00.000Z" }]
    render(<InsightSwimlanes lanes={multiDay} now={at} openAgentWindow={null} />)

    expect(screen.getByTitle(/^parser: Jun \d+ /)).toBeTruthy()
  })
})
