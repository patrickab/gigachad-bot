// Tests of the factory figure formats and task state words of lib/domain/factory.ts (contract gigachad-factory-formatters).
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { compactStateLabel, formatCost, formatDuration, formatTokens, TASK_STATE_LABELS, type FactoryShownState } from "@/lib/domain/factory"

describe("formatDuration", () => {
  it.each([
    [null, "?"],
    [0, "0s"],
    [42_400, "42s"],
    [59_400, "59s"],
    [59_600, "1m 0s"],
    [754_000, "12m 34s"],
    [3_599_000, "59m 59s"],
    [3_600_000, "1h 0m"],
    [3_900_000, "1h 5m"],
  ])("%s ms -> %s", (ms, expected) => {
    expect(formatDuration(ms)).toBe(expected)
  })
})

describe("formatTokens", () => {
  it.each([
    [undefined, "?"],
    [0, "0"],
    [999, "999"],
    [1_000, "1.0k"],
    [48_200, "48.2k"],
    [1_000_000, "1.0M"],
    [3_140_000, "3.1M"],
  ])("%s tokens -> %s", (count, expected) => {
    expect(formatTokens(count)).toBe(expected)
  })
})

describe("formatCost", () => {
  it.each([
    [null, "?"],
    [0, "$0.0000"],
    [0.0042, "$0.0042"],
    [0.01, "$0.01"],
    [0.093, "$0.09"],
    [12.5, "$12.50"],
  ])("%s dollars -> %s", (dollars, expected) => {
    expect(formatCost(dollars)).toBe(expected)
  })
})

describe("task state words", () => {
  it.each<[FactoryShownState, string]>([
    ["starting", "Launching session"],
    ["running", "Working"],
    ["waiting_answer", "Waiting for supervisor"],
    ["reviewing", "In wave review"],
    ["blocked", "Blocked"],
    ["interrupted", "Interrupted"],
    ["merging", "Merging"],
    ["done", "Done"],
    ["cancelled", "Cancelled"],
    ["unknown", "Unknown state"],
  ])("words %s as %s, in compact views in lower case", (state, words) => {
    expect(TASK_STATE_LABELS[state]).toBe(words)
    expect(compactStateLabel(state)).toBe(words.toLowerCase())
  })

  it("leaves text that names no task state as it is", () => {
    expect(compactStateLabel("pending")).toBe("pending")
  })
})
