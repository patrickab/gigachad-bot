// Plots on a faked Plotly: formulas, layout and theme, redraws, export, and the wheel in the desktop app.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { useState } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const draws = vi.hoisted(() => [] as Array<{ layout: Record<string, unknown> }>)

vi.mock("next/dynamic", async () => {
  // Inside vi.mock's factory a static import is unavailable; the module is fixed.
  const { default: createPlotlyComponent } = await import("react-plotly.js/factory")
  const fakePlotly = {
    react: async (element: HTMLElement, figure: { layout: Record<string, unknown> }) => { draws.push(figure); return element },
    newPlot: async (element: HTMLElement) => element,
    purge: () => {},
    Plots: { resize: () => {} },
  }
  const Plot = createPlotlyComponent(fakePlotly as never)
  return { default: () => Plot }
})

vi.mock("plotly.js-dist-min", () => ({ default: { toImage: async () => { throw new Error("no canvas") } } }))

import { hasFormula, PlotElement } from "@/components/content/PlotElement"
import { createDesktopPlatform } from "@/lib/platform/desktop"

const HOST_WIDTH_PX = 480

class MeasuredResizeObserver {
  constructor(private readonly callback: ResizeObserverCallback) {}
  observe() { this.callback([{ contentRect: { width: HOST_WIDTH_PX } } as ResizeObserverEntry], this as unknown as ResizeObserver) }
  disconnect() {}
}

describe("hasFormula", () => {
  it.each([
    ["title", { layout: { title: { text: "$x^2$" } } }, true],
    ["title given as a string", { layout: { title: "Plot of $x^2$" } }, true],
    ["axis title", { layout: { xaxis: { title: { text: "$\\alpha$" } } } }, true],
    ["trace name", { data: [{ name: "linear" }, { name: "$$e^x$$" }] }, true],
    ["annotation", { layout: { annotations: [{ text: "peak at $x_0$" }] } }, true],
    ["frame", { frames: [{ layout: { title: { text: "$t = 1$" } } }] }, true],
    ["no dollar", { data: [{ name: "x^2", x: [1, 2], y: [1, null] }], layout: { title: { text: "Squares" } } }, false],
    ["one price per text", { data: [{ name: "$5" }, { name: "$10" }], layout: { title: { text: "Price in $" }, yaxis: { tickprefix: "$" } } }, false],
    ["empty figure", {}, false],
  ])("%s", (_case, figure, expected) => {
    expect(hasFormula(figure)).toBe(expected)
  })
})

describe("PlotElement", () => {
  beforeEach(() => {
    draws.length = 0
    vi.stubGlobal("ResizeObserver", MeasuredResizeObserver)
    vi.stubGlobal("getComputedStyle", () => ({
      getPropertyValue: (property: string) => ({
        "--ink": "#1a1816",
        "--surface-elevated": "#f5f0e8",
        "--chart-grid": "#d8d0c4",
        "--font-sans": "Inter",
      })[property] ?? "",
    }))
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  async function drawnLayout(figure: React.ComponentProps<typeof PlotElement>["figure"]) {
    render(<PlotElement figure={figure} />)
    await act(async () => {})
    return draws.at(-1)!.layout
  }

  it("allocates a chart-height slice for each subplot row", async () => {
    const layout = await drawnLayout({
      data: [],
      layout: {
        yaxis: { domain: [0.55, 1] },
        yaxis2: { domain: [0.55, 1] },
        yaxis3: { domain: [0, 0.45] },
        yaxis4: { domain: [0, 0.45] },
      },
    })

    expect(layout).toMatchObject({ width: HOST_WIDTH_PX, height: 600 })
  })

  it("keeps model-provided grid and scene chrome aligned with the active theme", async () => {
    // The theme's own colours are not the contract: every axis takes the same theme colour instead of the model's
    type Axis = Record<string, unknown>
    const layout = await drawnLayout({
      data: [],
      layout: {
        xaxis: { gridcolor: "white" },
        xaxis2: { gridcolor: "white" },
        scene: { bgcolor: "black", xaxis: { gridcolor: "white", showbackground: true } },
      },
    }) as { xaxis: Axis; xaxis2: Axis; scene: { xaxis: Axis } }

    const grid = layout.xaxis.gridcolor
    expect(grid).not.toBe("white")
    for (const axis of [layout.xaxis, layout.xaxis2, layout.scene.xaxis]) {
      expect(axis).toMatchObject({ gridcolor: grid, zerolinecolor: grid, linecolor: grid })
    }
    expect(layout).toMatchObject({ paper_bgcolor: "transparent", plot_bgcolor: "transparent", scene: { bgcolor: "transparent", xaxis: { showbackground: false } } })
  })

  it.each([
    ["the light theme", () => document.documentElement.classList.add("light")],
    ["a custom theme", () => { document.documentElement.dataset.palette = "custom" }],
  ])("recolors an open plot for %s", async (_theme, switchTheme) => {
    const before = await drawnLayout({ data: [], layout: {} })
    vi.stubGlobal("getComputedStyle", () => ({ getPropertyValue: (property: string) => property === "--chart-grid" ? "#123456" : "" }))
    try {
      await act(async () => { switchTheme() })
      expect(before.xaxis).toMatchObject({ gridcolor: "#d8d0c4" })
      expect(draws.at(-1)!.layout.xaxis).toMatchObject({ gridcolor: "#123456" })
    } finally {
      document.documentElement.classList.remove("light")
      delete document.documentElement.dataset.palette
    }
  })

  it("does not redraw the plot when its host re-renders with the same figure", async () => {
    const figure = { data: [{ type: "scatter", x: [1], y: [1] }], layout: {} }
    let rerenderHost = () => {}
    function Host() {
      const [tick, setTick] = useState(0)
      rerenderHost = () => setTick(tick + 1)
      return <div data-tick={tick}><PlotElement figure={figure} /></div>
    }
    render(<Host />)
    await act(async () => {})
    expect(draws).toHaveLength(1)

    for (let i = 0; i < 20; i++) act(() => rerenderHost())
    await act(async () => {})

    expect(draws).toHaveLength(1)
  })

  it("leaves the desktop app's own zoom alone under a pinch", async () => {
    const { container } = render(<PlotElement figure={{ data: [], layout: {} }} />)
    await act(async () => {})
    const invoke = vi.fn(async (_command: string) => undefined)
    vi.stubGlobal("__GIGACHAD_DESKTOP__", { mode: "prod", serverOrigin: null })
    createDesktopPlatform(window, { invoke })
    invoke.mockClear()
    fireEvent.wheel(container.querySelector(".group button")!, { ctrlKey: true, deltaY: -5 })
    expect(invoke).not.toHaveBeenCalled()
  })

  it("shows that a drawn plot could not be exported, and nothing before it is drawn", async () => {
    render(<PlotElement figure={{ data: [], layout: {} }} />)
    const download = screen.getByRole("button", { name: "Download plot" })
    fireEvent.click(download)
    await act(async () => {})
    expect(screen.queryByRole("alert")).toBeNull()

    fireEvent.click(download)
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not download the plot")
  })
})
