// When the top bar turns into a card because content under it would be covered.
import { useState } from "react"
import { act, render } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { centerNeeds } from "@/components/ui/center"
import { NO_TOP_BAR_FIT, TopBarExtra, TopBarFitContext, type TopBarFit } from "@/components/ui/top-bar/TopBarFit"
import { TopBar } from "../TopBar"

// jsdom has no layout
const BOXES: Record<string, { left: number; width: number }> = {
  MAIN: { left: 0, width: 1000 },
  HEADER: { left: 0, width: 1000 },
  COLUMN: { left: 0, width: 1000 },
  GROUP: { left: 12, width: 300 },
}

beforeEach(() => {
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const key = this.tagName === "MAIN" ? "MAIN" : this.tagName === "HEADER" ? "HEADER" : this.classList.contains("gc-turn") ? "COLUMN" : "GROUP"
    const { left, width } = BOXES[key]
    return { left, right: left + width, width, top: 0, bottom: 0, height: 0, x: left, y: 0, toJSON() {} } as DOMRect
  })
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

it("asks for the room of all controls, of which only the model name gives way, down to the width of the context use", async () => {
  const widths: Record<string, number> = { reasoning: 40, model: 300, usage: 110, theme: 50 }
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    return { width: this.tagName === "HEADER" ? 900 : widths[(this as HTMLElement).dataset.testid ?? ""] ?? 0 } as DOMRect
  })
  const { getByTestId } = render(<main><TopBar adaptive
    left={<><div data-testid="reasoning" /><div data-testid="model" data-can-shrink /></>}
    right={<><div data-testid="usage" data-context-usage /><div data-testid="theme" /></>} /></main>)
  await flush()
  const barPadding = 24
  expect(centerNeeds.get()).toBe(40 + 110 + 110 + 50 + barPadding)
  expect(getByTestId("model").style.minWidth).toBe("110px")
})

const BAR_PX = 1000
/** Of the model's name and of the tokens, the parts that collapse. */
const NAME_PX = 100
const TOKENS_PX = 60
/** Of a control without its part that collapses. */
const PILL_PX = 34
/** How far a part collapses or unfolds from one measurement to the next. */
const EASED_PX = 30

/** Lays a bar out as a browser does: parts ease to their width, and a box is as wide as what it holds but never narrower than its `min-width`. */
function layOutBar() {
  const layout = { room: 0, eased: new Map<Element, number>() }
  const widthOf = (element: HTMLElement): number => {
    if (element.tagName === "MAIN" || element.tagName === "HEADER") return BAR_PX
    if (element.classList.contains("gc-turn")) return BAR_PX - 2 * layout.room
    if (element.hasAttribute("data-extra-inner")) return element.textContent === "name" ? NAME_PX : TOKENS_PX
    if (element.hasAttribute("data-extra-outer")) return layout.eased.get(element) ?? widthOf(element.firstElementChild as HTMLElement)
    const own = element.hasAttribute("data-pill") ? PILL_PX : 0
    const held = [...element.children].reduce((sum, child) => sum + widthOf(child as HTMLElement), own)
    return Math.max(held, parseFloat(element.style.minWidth) || 0)
  }
  const ease = () => {
    for (const part of document.querySelectorAll<HTMLElement>("[data-extra-outer]")) {
      const target = part.dataset.collapsed === "true" ? 0 : widthOf(part.firstElementChild as HTMLElement)
      const now = widthOf(part)
      layout.eased.set(part, now + Math.max(-EASED_PX, Math.min(EASED_PX, target - now)))
    }
  }
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const left = this.classList.contains("gc-turn") ? layout.room : 0
    const width = widthOf(this as HTMLElement)
    return { left, right: left + width, width } as DOMRect
  })
  return { layout, widthOf, ease }
}

/** A bar whose own fit collapses its name and its tokens, over a chat column. */
function BarOverChat({ hasModel = true }: { hasModel?: boolean }) {
  const [fit, setFit] = useState<TopBarFit>(NO_TOP_BAR_FIT)
  return (
    <main>
      <TopBarFitContext.Provider value={fit}>
        <TopBar adaptive onFit={setFit}
          left={hasModel && <div data-testid="model" data-can-shrink><div data-pill><TopBarExtra collapsed={fit.left}>name</TopBarExtra></div></div>}
          right={<div data-pill data-context-usage><TopBarExtra collapsed={fit.right}>tokens</TopBarExtra></div>} />
      </TopBarFitContext.Provider>
      <div data-turn-key="t1"><div className="gc-turn" /></div>
    </main>
  )
}

/** The states the bar goes through once the chat column leaves `room` px on both sides of it. */
async function statesAfter(room: number, bar: ReturnType<typeof layOutBar>): Promise<(string | undefined)[]> {
  bar.layout.room = room
  const states: (string | undefined)[] = []
  for (let measured = 0; measured < 12; measured += 1) {
    act(() => { window.dispatchEvent(new Event("resize")) })
    await flush()
    states.push(document.querySelector("header")?.dataset.fit)
    bar.ease()
  }
  return states
}

const SETTLED = 6

// Beside the column 146 px hold the name in full, 106 px the tokens, 46 px either control collapsed
it.each([
  { from: 200, to: 80, state: "compact" },
  { from: 20, to: 80, state: "compact" },
  { from: 20, to: 120, state: "compact" },
  { from: 80, to: 150, state: "full" },
  { from: 20, to: 150, state: "full" },
  { from: 80, to: 40, state: "card" },
  { from: 200, to: 40, state: "card" },
])("settles as $state when the room beside the column goes from $from to $to px", async ({ from, to, state }) => {
  const bar = layOutBar()
  render(<BarOverChat />)
  await statesAfter(from, bar)
  expect((await statesAfter(to, bar)).slice(-SETTLED)).toEqual(Array(SETTLED).fill(state))
})

it("lets a collapsed model name go down to its icon", async () => {
  const bar = layOutBar()
  const { getByTestId } = render(<BarOverChat />)
  await statesAfter(80, bar)
  expect(bar.widthOf(getByTestId("model"))).toBe(PILL_PX)
})

it("keeps no room for a model control that has left the bar", async () => {
  const bar = layOutBar()
  const { rerender } = render(<BarOverChat />)
  await statesAfter(200, bar)
  rerender(<BarOverChat hasModel={false} />)
  expect((await statesAfter(80, bar)).slice(-SETTLED)).toEqual(Array(SETTLED).fill("compact"))
})
