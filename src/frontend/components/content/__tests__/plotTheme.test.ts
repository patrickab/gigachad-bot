import { describe, expect, it } from "vitest"
import { themedPlotLayout, withAppNeutrals, type PlotTheme } from "../plotTheme"

const theme: PlotTheme = {
  isLight: false, ink: "rgb(180, 170, 160)", inkFaint: "rgb(100, 95, 90)", surfaceElevated: "rgb(30, 28, 26)", grid: "rgb(47, 44, 40)", traceLimits: [0, 1], sansFont: "Outfit",
}

describe("withAppNeutrals", () => {
  it("maps black and white marks to the ink and keeps other colors", () => {
    const traces = [
      { line: { color: "white", width: 2 } },
      { marker: { color: ["#fff", "#1f77ff", "rgba(0,0,0,0.5)"], line: { color: "#ffffff" } } },
    ]
    expect(withAppNeutrals(traces, theme)).toEqual([
      { line: { color: theme.ink, width: 2 } },
      { marker: { color: [theme.ink, "#1f77ff", "rgba(180, 170, 160, 0.5)"], line: { color: theme.surfaceElevated } } },
    ])
  })

  it("lifts a grey that would vanish on the card, and only there", () => {
    const line = { line: { color: "#555555" } }
    expect(withAppNeutrals(line, theme).line.color).toBe(theme.ink)
    expect(withAppNeutrals(line, { ...theme, isLight: true }).line.color).toBe("#555555")
  })

  it("leaves color scales, transparent fills and data untouched", () => {
    const trace = { x: ["white", "black"], marker: { color: [1, 2], colorscale: [[0, "white"], [1, "black"]] }, fillcolor: "rgba(0,0,0,0)" }
    expect(withAppNeutrals(trace, theme)).toEqual(trace)
  })

  it("gives neutral text of any shade the ink, colored text keeps its color", () => {
    const annotations = [{ font: { color: "#555" } }, { font: { color: "#2a3f5f" } }, { font: { color: "#ff5500" } }]
    expect(withAppNeutrals({ annotations }, theme).annotations.map(({ font }) => font.color)).toEqual([theme.ink, theme.ink, "#ff5500"])
  })
})

it("themes sliders and buttons and keeps what they do", () => {
  const layout = themedPlotLayout({ sliders: [{ active: 3, bgcolor: "white" }], updatemenus: [{ type: "buttons" }] }, theme, null)
  expect(layout.sliders).toEqual([expect.objectContaining({ active: 3, bgcolor: theme.grid, font: { color: theme.ink } })])
  expect(layout.updatemenus).toEqual([expect.objectContaining({ type: "buttons", bgcolor: theme.surfaceElevated })])
})

describe("trace colors", () => {
  const firstTrace = (part: Partial<PlotTheme>) => (themedPlotLayout({}, { ...theme, ...part }, null).colorway as string[])[0]

  it("keep the app's own shades until a custom theme's surfaces come too close", () => {
    expect(firstTrace({})).toBe("oklch(72% 0.11 250)")
    expect(firstTrace({ isLight: true })).toBe("oklch(52% 0.13 250)")
    expect(firstTrace({ traceLimits: [0.8, 1] })).toBe("oklch(80% 0.11 250)")
    expect(firstTrace({ isLight: true, traceLimits: [0, 0.4] })).toBe("oklch(40% 0.13 250)")
  })
})
