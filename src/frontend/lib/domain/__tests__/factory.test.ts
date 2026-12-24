// Tests of the factory formatters of lib/domain/factory.ts (contract gigachad-factory-formatters).
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { formatCost, formatDuration } from "@/lib/domain/factory"

describe("formatDuration", () => {
  it.each([
    [0, "0s"],
    [42_900, "42s"],
    [59_999, "59s"],
    [60_000, "1m00s"],
    [177_000, "2m57s"],
    [480_000, "8m00s"],
    [3_599_999, "59m59s"],
    [3_600_000, "1h00m"],
    [3_900_000, "1h05m"],
    [-5_000, "0s"],
  ])("%d ms -> %s", (ms, expected) => {
    expect(formatDuration(ms)).toBe(expected)
  })
})

describe("formatCost", () => {
  it.each([
    [0, "$0.000"],
    [0.004, "$0.004"],
    [0.093, "$0.093"],
    [0.1, "$0.10"],
    [0.93, "$0.93"],
    [12.5, "$12.50"],
  ])("%s dollars -> %s", (dollars, expected) => {
    expect(formatCost(dollars)).toBe(expected)
  })
})
