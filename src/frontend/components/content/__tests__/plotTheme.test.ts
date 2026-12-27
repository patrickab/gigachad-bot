import { describe, expect, it, vi } from "vitest"
import { reportFigure, themedPlotLayout, withAppColors, type PlotTheme } from "../plotTheme"

const theme: PlotTheme = {
  isLight: false, ink: "rgb(180, 170, 160)", strongInk: "rgb(236, 232, 226)", inkFaint: "rgb(100, 95, 90)", surfaceElevated: "rgb(30, 28, 26)", grid: "rgb(47, 44, 40)", traceLimits: [0, 1], sansFont: "Outfit",
}

const light: PlotTheme = { ...theme, isLight: true, strongInk: "rgb(20, 18, 16)", surfaceElevated: "rgb(255, 254, 252)" }

const luminance = (color: string) => {
  const parts = color.startsWith("#") ? (color.slice(1).match(/../g) ?? []).map((pair) => parseInt(pair, 16)) : (color.match(/[\d.]+/g) ?? []).map(Number)
  const [r, g, b] = parts.map((channel) => channel / 255).map((channel) => channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4)
  return 0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
}
/** Above 1 where the first color is the lighter one. */
const contrast = (one: string, other: string) => luminance(one) / luminance(other)

const COLORS = [
  "#ffffff", "#000000", "#1e3a8a", "#1f77b4", "#2563eb", "#0000ff", "#dc2626", "#d62728", "#ff0000", "#2ca02c", "#00ff00", "#ff7f0e", "#00cc96", "#17becf",
  "#2ecc71", "#f39c12", "#ffff00", "#60a5fa", "#9467bd", "#e6e6fa", "#fff3cd", "#d3d3d3", "#808080", "#555555", "#111111",
]

describe("withAppColors", () => {
  const colorsOf = (used: PlotTheme) => withAppColors({ data: COLORS.map((color) => ({ line: { color } })) }, used)
    .data?.map((trace) => (trace as { line: { color: string } }).line.color) ?? []

  it("turns every contrast around by the same rule on a dark card, so any text fits any box", () => {
    const shown = colorsOf(theme)
    const power = Math.log(contrast(theme.strongInk, theme.surfaceElevated)) / Math.log(21)
    COLORS.forEach((text, i) => COLORS.forEach((box, j) => {
      const expected = contrast(box, text) ** power
      expect(contrast(shown[i], shown[j]) / expected, `${text} on ${box}`).toBeCloseTo(1, 0.9)
    }))
  })

  it("keeps every color on a light card, where black and white take the app's tones", () => {
    expect(colorsOf(light)).toEqual([light.surfaceElevated, light.strongInk, ...COLORS.slice(2)])
  })

  it("gives one color the same place wherever it is written", () => {
    const color = "#1e3a8a"
    const [navy] = colorsOf(theme).slice(2)
    const { data, layout } = withAppColors({
      data: [
        { type: "bar", marker: { color: [color, 3], line: { color } }, textfont: { color } }, { type: "pie", marker: { colors: [color] } },
        { type: "table", header: { fill: { color: [[color]] }, font: { color } } },
      ],
      layout: { shapes: [{ fillcolor: color, label: { font: { color } } }], annotations: [{ bgcolor: color, font: { color } }], legend: { bgcolor: color } },
    }, theme)
    expect(data).toEqual([
      { type: "bar", marker: { color: [navy, 3], line: { color: navy } }, textfont: { color: navy } }, { type: "pie", marker: { colors: [navy] } },
      { type: "table", header: { fill: { color: [[navy]] }, font: { color: navy } } },
    ])
    expect(layout).toEqual({
      shapes: [{ fillcolor: navy, label: { font: { color: navy } } }], annotations: [{ bgcolor: navy, font: { color: navy } }], legend: { bgcolor: navy },
    })
  })

  it("keeps the alpha of a color only the browser can read", () => {
    const pixels: Record<string, number[]> = { "hsla(210, 80%, 50%, 0.2)": [25, 128, 230, 51], "hsla(0, 0%, 0%, 0)": [0, 0, 0, 0] }
    const context = { fillStyle: "", fillRect: () => {}, getImageData: () => ({ data: pixels[context.fillStyle] }) }
    vi.stubGlobal("CSS", { supports: () => true })
    const canvas = vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(context as never)
    try {
      const shown = (fillcolor: string, used = theme) => withAppColors({ data: [{ fillcolor }] }, used).data
      expect(shown("hsla(210, 80%, 50%, 0.2)")).toEqual(shown("rgba(25, 128, 230, 0.2)"))
      for (const used of [theme, light]) expect(shown("hsla(0, 0%, 0%, 0)", used)).toEqual([{ fillcolor: "hsla(0, 0%, 0%, 0)" }])
    } finally {
      canvas.mockRestore()
      vi.unstubAllGlobals()
    }
  })

  it("keeps the alpha, and leaves transparent fills, plain data and unknown colors alone", () => {
    const trace = { x: ["white", "black"], line: { color: "rgba(255, 255, 255, 0.7)" }, fillcolor: "rgba(0,0,0,0)", marker: { color: "nonsense" } }
    expect(withAppColors({ data: [trace] }, theme).data).toEqual([{ ...trace, line: { color: "rgba(30, 28, 26, 0.7)" } }])
  })

  describe("color scales", () => {
    const colorscale = [[0, "white"], [1, "black"]]
    const black = { color: "black" }

    it("stay as written, and so does the text on what they color", () => {
      const heatmap = { type: "heatmap", colorscale, textfont: black }
      const marks = { type: "bar", marker: { color: [1, 2], colorscale }, textfont: black }
      const nodes = { mode: "markers+text", marker: { color: [1, 2] }, textfont: black }
      const data = [marks, nodes]
      expect(withAppColors({ data: [heatmap] }, theme).data).toEqual([heatmap])
      expect(withAppColors({ data, layout: { coloraxis: { colorscale } } }, theme)).toMatchObject({ data, layout: { coloraxis: { colorscale } } })
      expect(withAppColors({ data: [marks] }, theme).data).toMatchObject([{ outsidetextfont: { color: theme.strongInk } }])
      expect(withAppColors({ data: [{ ...nodes, textposition: "top center" }] }, theme).data).toMatchObject([{ textfont: { color: theme.strongInk } }])
    })

    it("leave lines without a filling, and the labels of a 3D scene, on the card", () => {
      const ink = { color: theme.strongInk }
      for (const type of ["contour", "histogram2dcontour"]) {
        const lines = { type, contours: { coloring: "none" }, line: black }
        expect(withAppColors({ data: [lines, { line: black }] }, theme).data, type).toMatchObject([{ line: ink }, { line: ink }])
        expect(withAppColors({ data: [{ type }, { line: black }] }, theme).data, type).toMatchObject([{ type }, { line: black }])
      }
      expect(withAppColors({ data: [{ type: "contour" }], layout: { scene: { annotations: [{ font: black }] } } }, theme).layout)
        .toEqual({ scene: { annotations: [{ font: ink }] } })
    })

    it("keep what stands on them through a second axis laid over theirs", () => {
      const figure = {
        data: [{ type: "heatmap" }, { yaxis: "y2", line: black }, { yaxis: "y3", line: black }],
        layout: { yaxis2: { overlaying: "y" }, yaxis3: {}, shapes: [{ yref: "y2", line: black }] },
      }
      const { data, layout } = withAppColors(figure, theme)
      expect(data).toMatchObject([{}, { line: black }, { line: { color: theme.strongInk } }])
      expect(layout).toMatchObject({ shapes: [{ line: black }] })
    })

    it("share no object with the figure, for Plotly writes into what it draws, but its data", () => {
      const x = [1, 2]
      const figure = {
        data: [{ type: "heatmap", colorscale }, { x, line: { ...black }, marker: { line: { ...black } } }, { type: "bar", xaxis: "x2", marker: { color: [1], colorscale }, textfont: { ...black } }],
        layout: { annotations: [{ font: { ...black } }], shapes: [{ line: { ...black } }] },
      }
      const before = structuredClone(figure)
      const { data, layout } = withAppColors(figure, theme) as unknown as typeof figure
      expect(data[1].x).toBe(x)
      const parts = [data[1].line, data[1].marker?.line, data[2].textfont, layout.annotations[0].font, layout.shapes[0].line]
      for (const part of parts) Object.assign(part as object, { color: "red" })
      expect(figure).toEqual(before)
    })

    it("keep the colors of all that is drawn over them, but not of the bar's own labels beside the plot", () => {
      const figure = {
        data: [{ type: "heatmap", colorscale, colorbar: { tickfont: black } }, { mode: "lines", line: black }, { mode: "lines", xaxis: "x2", line: black }, { type: "pie", textfont: black }],
        layout: {
          annotations: [{ font: black }, { xref: "paper", yref: "paper", font: black }, { xref: "x2", font: black }],
          shapes: [{ yref: "paper", line: black }, { xref: "x2", yref: "y domain", line: black }],
        },
        frames: [{ data: [{ line: black }], traces: [1] }, { data: [{ line: black }], traces: [2] }],
      }
      const ink = { color: theme.strongInk }
      expect(withAppColors(figure, theme)).toEqual({
        data: [{ type: "heatmap", colorscale, colorbar: { tickfont: ink } }, { mode: "lines", line: black }, { mode: "lines", xaxis: "x2", line: ink }, { type: "pie", textfont: ink }],
        layout: {
          annotations: [{ font: black }, { xref: "paper", yref: "paper", font: ink }, { xref: "x2", font: ink }],
          shapes: [{ yref: "paper", line: black }, { xref: "x2", yref: "y domain", line: ink }],
        },
        frames: [{ data: [{ line: black }], traces: [1] }, { data: [{ line: ink }], traces: [2] }],
      })
    })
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

describe("a report", () => {
  const size = { width: 700, height: 420 }
  const figure = {
    data: [{ type: "bar", y: [1, 2], marker: { color: "#1e3a8a" } }, { y: [3] }],
    layout: {
      title: { text: "Linear" }, xaxis: { title: { text: "t" } }, yaxis: { type: "linear" }, scene: {}, map: { zoom: 1 }, sliders: [{ active: 0 }],
      updatemenus: [{ buttons: [{ method: "restyle", args: [{ "marker.color": "#dc143c" }] }] }],
    },
    frames: [{ data: [{ y: [5, 6], marker: { color: "#a74541" } }] }],
  }
  /** What Plotly holds after it drew the figure in a theme. */
  const drawnIn = (used: PlotTheme) => {
    const { data, layout, frames } = withAppColors(figure, used)
    return structuredClone({
      data: data as Record<string, unknown>[],
      layout: themedPlotLayout(layout ?? {}, used, size) as Record<string, Record<string, unknown>>,
      frames: frames as { data: Record<string, unknown>[] }[],
    })
  }

  it("keeps every written color, whatever stands on what", () => {
    const written = {
      data: [{ type: "table", cells: { fill: { color: "lavender" }, font: { color: "black" } } }, { line: { color: "#cccccc" } }],
      layout: {
        annotations: [{ bgcolor: "#1e3a8a", font: { color: "white" } }], shapes: [{ fillcolor: "rgba(255,255,255,0.7)" }, { fillcolor: "#1e3a8a", label: { font: { color: "white" } } }],
      },
    }
    for (const used of [theme, light]) {
      const shown = withAppColors(written, used)
      const report = reportFigure(written, { data: shown.data, layout: themedPlotLayout(shown.layout ?? {}, used, size) }, used, size)
      expect(report.data).toEqual(written.data)
      expect(report.layout).toMatchObject(written.layout)
    }
  })

  for (const used of [theme, light]) {
    describe(`from the ${used.isLight ? "light" : "dark"} app`, () => {
      it("has the written colors on white", () => {
        const { data, layout } = reportFigure(figure, drawnIn(used), used, size)
        expect(data).toEqual(figure.data)
        expect(layout).toMatchObject({ paper_bgcolor: "#ffffff", width: 700, xaxis: { title: { text: "t" }, gridcolor: "#e1dfda" } })
      })

      it("keeps all that a button, a slider or the mouse changed", () => {
        const drawn = drawnIn(used)
        Object.assign(drawn.data[0], { type: "scatter", y: [10, 20] })
        Object.assign(drawn.data[1], { visible: "legendonly" })
        drawn.layout.title.text = "Log"
        Object.assign(drawn.layout.yaxis, { type: "log", range: [0, 1.3] })
        Object.assign(drawn.layout.map, { zoom: 5 })
        Object.assign(drawn.layout.scene, { camera: { eye: { x: 2 } } })
        Object.assign(drawn.layout.sliders, [{ ...(drawn.layout.sliders as unknown as object[])[0], active: 1 }])
        const { data, layout } = reportFigure(figure, drawn, used, size)
        expect(data).toEqual([{ type: "scatter", y: [10, 20], marker: { color: "#1e3a8a" } }, { y: [3], visible: "legendonly" }])
        expect(layout).toMatchObject({
          title: { text: "Log" }, yaxis: { type: "log", range: [0, 1.3], gridcolor: "#e1dfda" }, map: { zoom: 5 }, scene: { camera: { eye: { x: 2 } } }, sliders: [{ active: 1 }],
        })
      })

      it("has the written colors of a shown frame and of a color chosen by a button", () => {
        const drawn = drawnIn(used)
        Object.assign(drawn.data[0], drawn.frames[0].data[0])
        expect(reportFigure(figure, drawn, used, size).data[0]).toEqual({ type: "bar", y: [5, 6], marker: { color: "#a74541" } })
        const [{ buttons }] = drawn.layout.updatemenus as unknown as { buttons: { args: [Record<string, string>] }[] }[]
        drawn.data[0].marker = { color: buttons[0].args[0]["marker.color"] }
        expect(reportFigure(figure, drawn, used, size).data[0]).toMatchObject({ marker: { color: "#dc143c" } })
      })
    })
  }
})
