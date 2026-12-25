/** TopBar's fit against the chat column: measured from fake rects, re-measured when cards arrive or the window resizes. */
import { act, render } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { NO_TOP_BAR_FIT, type TopBarFit } from "@/components/ui/top-bar/TopBarFit"
import { TopBar } from "../TopBar"

// jsdom has no layout: every element gets the box its test name gives it
const BOXES: Record<string, { left: number; width: number }> = {
  MAIN: { left: 0, width: 1000 },
  HEADER: { left: 0, width: 1000 },
  COLUMN: { left: 0, width: 1000 },
  GROUP: { left: 12, width: 300 },
}

class FakeObserver {
  observe() {}
  disconnect() {}
}

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", FakeObserver)
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const key = this.tagName === "MAIN" ? "MAIN" : this.tagName === "HEADER" ? "HEADER" : this.classList.contains("gc-turn") ? "COLUMN" : "GROUP"
    const { left, width } = BOXES[key]
    return { left, right: left + width, width, top: 0, bottom: 0, height: 0, x: left, y: 0, toJSON() {} } as DOMRect
  })
  // One animation frame is one microtask turn here
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => setTimeout(() => callback(0), 0) as unknown as number)
  vi.stubGlobal("cancelAnimationFrame", (handle: number) => clearTimeout(handle))
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

const flush = () => act(() => new Promise((resolve) => setTimeout(resolve, 5)))

it("turns the bar into a card once a card mounts under it that its collapsed groups would cover", async () => {
  const fits: TopBarFit[] = []
  const { container } = render(<main><TopBar adaptive left={<span>left</span>} right={<span>right</span>} onFit={(fit) => fits.push(fit)} /></main>)
  await flush()
  expect(fits.at(-1) ?? NO_TOP_BAR_FIT).toEqual(NO_TOP_BAR_FIT)

  // The first card arrives after the bar, nothing resizes
  const turn = document.createElement("div")
  turn.setAttribute("data-turn-key", "t1")
  const card = document.createElement("div")
  card.className = "gc-turn"
  turn.appendChild(card)
  container.querySelector("main")!.appendChild(turn)
  await flush()

  expect(fits.at(-1)).toEqual({ card: true, left: false, right: false })
})

it("leaves a bar that is not adaptive alone", async () => {
  const onFit = vi.fn()
  const { container } = render(<main><TopBar left={<span>left</span>} onFit={onFit} /><div data-turn-key="t1"><div className="gc-turn" /></div></main>)
  await flush()
  expect(onFit).not.toHaveBeenCalled()
  expect(container.querySelector("header")).toHaveAttribute("data-fit", "full")
})

it("leaves the bar clear while its groups sit beside the column, and turns it into a card once a resize makes them overlap", async () => {
  const fullColumn = BOXES.COLUMN
  BOXES.COLUMN = { left: 350, width: 300 }
  try {
    const fits: TopBarFit[] = []
    render(<main><TopBar adaptive left={<span>left</span>} right={<span>right</span>} onFit={(fit) => fits.push(fit)} /><div data-turn-key="t1"><div className="gc-turn" /></div></main>)
    await flush()
    expect(fits.at(-1) ?? NO_TOP_BAR_FIT).toEqual(NO_TOP_BAR_FIT)

    BOXES.COLUMN = fullColumn
    act(() => { window.dispatchEvent(new Event("resize")) })
    await flush()
    expect(fits.at(-1)).toEqual({ card: true, left: false, right: false })
  } finally {
    BOXES.COLUMN = fullColumn
  }
})
