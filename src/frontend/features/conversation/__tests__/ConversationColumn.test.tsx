/** ConversationColumn: windowing, keyboard focus, the clip under the top bar and column resizing, on jsdom without layout. */
import { act, fireEvent, render, screen } from "@testing-library/react"
import { MotionGlobalConfig } from "framer-motion"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { NO_TOP_BAR_FIT, TopBarFitContext } from "@/components/ui/top-bar/TopBarFit"
import { FindBar } from "@/components/ui/FindBar"
import { KeyScope } from "@/contexts/KeyScope"
import { revealHit } from "@/lib/findInPage"
import { scrollForReader } from "@/lib/readerScroll"
import { ConversationColumn, TURN_PAGE_SIZE, type ConversationReveal, type ConversationTurn } from "../ConversationColumn"

// The test setup turns motion off; a test that needs it turns it on
const motionState = vi.hoisted(() => ({ isOn: false }))
vi.mock("framer-motion", async (importOriginal) => {
  const framerMotion = await importOriginal<typeof import("framer-motion")>()
  framerMotion.MotionGlobalConfig.skipAnimations = true
  return { ...framerMotion, useReducedMotion: () => !motionState.isOn }
})

interface TestTurn extends ConversationTurn { answer: string }

function turnsOf(count: number, { live = false, streaming = "" } = {}): TestTurn[] {
  return Array.from({ length: count }, (_, index) => ({
    key: `k${index}`,
    label: `Prompt ${index}`,
    live: live && index === count - 1,
    answer: `Answer ${index}${index === count - 1 ? streaming : ""}`,
  }))
}

function Column({ turns, onLoadEarlier, reveal = null, followSeq, after, readOnly }: { turns: TestTurn[]; onLoadEarlier?: () => void; reveal?: ConversationReveal | null; followSeq?: number; after?: string; readOnly?: boolean }) {
  return (
    <ConversationColumn
      turns={turns}
      onLoadEarlier={onLoadEarlier}
      followSeq={followSeq}
      readOnly={readOnly}
      renderAfter={(turn) => (turn.key === after ? <hr aria-label="After" /> : null)}
      renderPreview={(turn) => (turn.answer ? <p>{turn.answer}</p> : null)}
      previewText={(turn) => turn.answer}
      searchText={(turn) => `${turn.label}\n\n${turn.answer}`}
      renderBody={(turn, _index, collapse) => (
        <>
          <p>{turn.label}</p>
          {collapse && <button type="button" onClick={collapse}>Collapse</button>}
          <p>{turn.answer}</p>
        </>
      )}
      reveal={reveal}
    />
  )
}

// jsdom has no layout: content height follows the text, the viewport is 100px, scrollTop is stored as set
const scrollTops = new WeakMap<Element, number>()
beforeEach(() => {
  vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockImplementation(function (this: HTMLElement) { return (this.textContent ?? "").length * 10 })
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockImplementation(() => 100)
  Object.defineProperty(HTMLElement.prototype, "scrollTop", {
    configurable: true,
    get(this: HTMLElement) { return scrollTops.get(this) ?? 0 },
    set(this: HTMLElement, value: number) { scrollTops.set(this, value) },
  })
})
afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  Reflect.deleteProperty(HTMLElement.prototype, "scrollTop")
  Reflect.deleteProperty(HTMLElement.prototype, "setPointerCapture")
})

describe("ConversationColumn window", () => {
  it("fills the previews in view at the end it opens at, not those at the top it scrolled away from", () => {
    vi.stubGlobal("IntersectionObserver", class { observe() {} disconnect() {} })
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      const scroller = this.closest("[data-chat-column]")?.parentElement
      const index = Number(this.closest("[data-turn-key]")?.getAttribute("data-turn-key")?.slice(1))
      const isScrolledToEnd = (scroller?.scrollTop ?? 0) > 0
      return new DOMRect(0, isScrolledToEnd ? (index - 9) * 1000 : index * 1000, 100, 100)
    })
    const { container } = render(<Column turns={turnsOf(11)} />)
    const isFilled = (key: string) => container.querySelector(`[data-turn-key="${key}"] [data-preview-pending]`) === null
    expect(["k0", "k9"].map(isFilled)).toEqual([false, true])
  })

  it("stays at a hit the find bar reveals before the reader touched the column", () => {
    const resized: (() => void)[] = []
    vi.stubGlobal("ResizeObserver", class {
      constructor(callback: () => void) { resized.push(callback) }
      observe() {}
      unobserve() {}
      disconnect() {}
    })
    const { container } = render(<Column turns={turnsOf(5)} />)
    const scroller = container.firstElementChild as HTMLElement
    const resize = () => act(() => resized.forEach((callback) => callback()))
    scroller.scrollTop = 0
    resize()
    expect(scroller.scrollTop).toBe(scroller.scrollHeight)

    scroller.style.overflowY = "auto"
    scroller.scrollBy = () => { scroller.scrollTop = 30 }
    const hit = document.createRange()
    hit.selectNodeContents(screen.getByText("Prompt 4"))
    hit.getBoundingClientRect = () => new DOMRect(0, -500, 10, 20)
    revealHit(hit)
    resize()
    expect(scroller.scrollTop).toBe(30)
  })

  it("stops holding the end once it is scrolled for the reader", () => {
    const resized: (() => void)[] = []
    vi.stubGlobal("ResizeObserver", class {
      constructor(callback: () => void) { resized.push(callback) }
      observe() {}
      unobserve() {}
      disconnect() {}
    })
    const { container } = render(<Column turns={turnsOf(5)} readOnly />)
    const scroller = container.firstElementChild as HTMLElement
    scroller.scrollBy = () => { scroller.scrollTop = 30 }
    scrollForReader(scroller, { top: -100, left: 0 })
    act(() => resized.forEach((callback) => callback()))
    expect(scroller.scrollTop).toBe(30)
  })

  it("keeps the read window while the reader is away from the end, and loads earlier turns on request", () => {
    const { container, rerender } = render(<Column turns={turnsOf(45)} />)
    const scroller = container.firstElementChild as HTMLElement
    scroller.scrollTop = 0
    fireEvent.scroll(scroller)

    rerender(<Column turns={turnsOf(60)} />)
    expect(screen.getByText(`Prompt ${45 - TURN_PAGE_SIZE}`)).toBeTruthy()
    expect(scroller.scrollTop).toBe(0)

    fireEvent.click(screen.getByRole("button", { name: "Show earlier turns" }))
    expect(screen.getByText(`Prompt ${45 - 2 * TURN_PAGE_SIZE}`)).toBeTruthy()
  })
})

describe("ConversationColumn when a new turn arrives", () => {
  const isOpen = (index: number) => screen.queryByText(`Prompt ${index}`, { selector: "p" }) !== null

  it("keeps the view and the open card of a reader away from the end", () => {
    const { container, rerender } = render(<Column turns={turnsOf(3)} />)
    const scroller = container.firstElementChild as HTMLElement
    scroller.scrollTop = 0
    fireEvent.scroll(scroller)
    rerender(<Column turns={turnsOf(4)} />)
    expect(isOpen(2)).toBe(true)
    expect(scroller.scrollTop).toBe(0)
  })

  it("collapses the card before it for a reader at the end", () => {
    const { rerender } = render(<Column turns={turnsOf(3)} />)
    rerender(<Column turns={turnsOf(4)} />)
    expect(isOpen(2)).toBe(false)
    expect(isOpen(3)).toBe(true)
  })
})

describe("ConversationColumn with turns not loaded yet", () => {
  it("asks for them once every loaded turn is mounted, then mounts a page of them", async () => {
    const all = turnsOf(60)
    const onLoadEarlier = vi.fn()
    const { container, rerender } = render(<Column turns={all.slice(50)} onLoadEarlier={onLoadEarlier} />)
    const scroller = container.firstElementChild as HTMLElement
    scroller.scrollTop = 0
    expect(onLoadEarlier).not.toHaveBeenCalled()
    fireEvent.scroll(scroller)
    expect(onLoadEarlier).toHaveBeenCalledOnce()

    fireEvent.click(screen.getByRole("button", { name: "Show earlier turns" }))

    rerender(<Column turns={all} />)
    expect(await screen.findByText(`Prompt ${50 - TURN_PAGE_SIZE}`)).toBeTruthy()
    expect(screen.queryByText(`Prompt ${49 - TURN_PAGE_SIZE}`)).toBeNull()
  })

  it("keeps the mounted turns when older ones arrive unasked, also when the first turn joined one of them", () => {
    const all = turnsOf(60)
    const { container, rerender } = render(<Column turns={[{ ...all[30], key: "cut" }, ...all.slice(31)]} onLoadEarlier={vi.fn()} />)
    const scroller = container.firstElementChild as HTMLElement
    fireEvent.click(screen.getByRole("button", { name: "Show earlier turns" }))
    scroller.scrollTop = 0
    fireEvent.scroll(scroller)
    expect(screen.getByText("Prompt 30")).toBeTruthy()

    rerender(<Column turns={all} />)
    expect(screen.getByText("Prompt 30")).toBeTruthy()
    expect(screen.queryByText("Prompt 29")).toBeNull()
    expect(scroller.scrollTop).toBe(0)
  })

  it("mounts none above a search hit when the search loaded them, also a hit among them", () => {
    const all = turnsOf(60)
    const keyOf = (index: number) => ({ key: all[index].key })
    const { rerender } = render(<Column turns={all.slice(30)} reveal={{ ...keyOf(30), seq: 1 }} />)
    rerender(<Column turns={all} reveal={{ ...keyOf(30), seq: 1 }} />)
    expect(screen.getByText("Prompt 30")).toBeTruthy()
    expect(screen.queryByText("Prompt 29")).toBeNull()

    rerender(<Column turns={all} reveal={{ ...keyOf(10), seq: 2 }} />)
    expect(screen.getByText("Prompt 10")).toBeTruthy()
    expect(screen.queryByText("Prompt 9")).toBeNull()
  })

  it("mounts a search hit that arrives with the loaded turns", () => {
    const all = turnsOf(60)
    const { container, rerender } = render(<Column turns={all.slice(50)} />)
    const scroller = container.firstElementChild as HTMLElement
    scroller.scrollTop = 0
    fireEvent.scroll(scroller)
    rerender(<Column turns={all} reveal={{ key: all[20].key, seq: 1 }} />)
    expect(screen.getByText("Prompt 20")).toBeTruthy()
    expect(screen.queryByText("Prompt 19")).toBeNull()
  })
})

describe("ConversationColumn keyboard focus", () => {
  const key = (init: KeyboardEventInit, target: EventTarget = document.body) => act(() => { target.dispatchEvent(new KeyboardEvent("keydown", { bubbles: true, cancelable: true, ...init })) })

  it("reaches one column only: the one whose surface holds the key, else the first", () => {
    const sidebar = document.createElement("button")
    document.body.append(sidebar)
    render(<><div data-testid="first"><Column turns={turnsOf(3)} /></div><div data-testid="second"><Column turns={turnsOf(3)} /></div></>)
    const focusedIn = (id: string) => screen.getByTestId(id).querySelectorAll(".gc-turn[data-focused]").length
    const composer = document.createElement("textarea")
    screen.getByTestId("second").append(composer)
    key({ key: "ArrowUp", ctrlKey: true }, composer)
    expect([focusedIn("first"), focusedIn("second")]).toEqual([0, 1])

    key({ key: "ArrowUp", ctrlKey: true }, sidebar)
    expect(focusedIn("first") + focusedIn("second")).toBe(2)
    sidebar.remove()
  })

  it("leaves the keys pressed in a window over it alone", () => {
    const { container } = render(<><Column turns={turnsOf(3)} /><KeyScope><button>drawing</button></KeyScope></>)
    key({ key: "ArrowUp", ctrlKey: true }, screen.getByRole("button", { name: "drawing" }))
    expect(container.querySelector(".gc-turn[data-focused]")).toBeNull()
  })
})

describe("ConversationColumn edges", () => {
  /** jsdom has no `PointerEvent`: a mouse event of a pointer type keeps `clientX`. */
  const pointer = (type: string, clientX: number) => new MouseEvent(type, { bubbles: true, clientX })

  it.each([
    { state: "a clear bar", fit: NO_TOP_BAR_FIT, clipPath: "" },
    { state: "a compact bar", fit: { left: true, right: true, card: false }, clipPath: "" },
    {
      state: "a bar over the column",
      fit: { left: false, right: false, card: true },
      clipPath: "inset(0 max(0px, calc((100% - calc(min(100%, 960px) - 2 * var(--gc-turn-side-margin))) / 2)) round var(--gc-turn-radius) var(--gc-turn-radius) 0 0)",
    },
  ])("under $state, clips the scroller to the cards' width only when the bar covers the column", ({ fit, clipPath }) => {
    const { container } = render(<TopBarFitContext.Provider value={fit}><Column turns={turnsOf(30)} /></TopBarFitContext.Provider>)
    const scroller = container.firstElementChild as HTMLElement
    scroller.scrollTop = 200
    fireEvent.scroll(scroller)
    expect(scroller.style.clipPath).toBe(clipPath)
    expect(scroller.style.marginTop).toBe("")
    expect(scroller.style.paddingTop).toBe("")
  })

  it("resizes the column from strips on the open card's own edges, inside the clip", () => {
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(960)
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(2000)
    // jsdom has no pointer capture: the drag's moves and release reach the strip itself
    HTMLElement.prototype.setPointerCapture = () => {}
    const { container } = render(<Column turns={turnsOf(1)} />)
    const strips = container.querySelectorAll(".gc-turn > [aria-hidden='true']")
    expect(strips).toHaveLength(2)

    fireEvent(strips[1], pointer("pointerdown", 500))
    fireEvent(strips[1], pointer("pointermove", 550))
    fireEvent(strips[1], pointer("pointerup", 550))
    expect(container.querySelector<HTMLElement>("[data-chat-column]")!.style.maxWidth).toBe("1060px")
  })
})

describe("ConversationColumn turn rail", () => {
  it("shows the open card of the turn under the pointer and mounts, opens and glides to it on click", () => {
    vi.useFakeTimers()
    const { container } = render(<Column turns={turnsOf(45)} />)
    const strip = container.querySelector<HTMLElement>("[data-turn-rail] > div")!
    expect(strip.children).toHaveLength(45)
    vi.spyOn(strip, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 16, 450))
    const scroller = container.querySelector<HTMLElement>("[data-chat-column]")!.parentElement!
    scroller.scrollTop = 900
    // k2 starts at 300 in the content
    const rect = vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      return new DOMRect(0, this.getAttribute("data-turn-key") === "k2" ? 300 - scroller.scrollTop : 0, 0, 0)
    })

    fireEvent.mouseMove(strip, { clientY: 25 })
    const card = container.querySelector<HTMLElement>("[data-turn-rail-card]")!
    expect(card.querySelector('.gc-turn[data-expanded="true"]')).toHaveTextContent(/^Prompt 2Answer 2$/)
    expect(container.querySelector('[data-turn-key="k2"]')).toBeNull()

    fireEvent.click(card)
    expect(scroller.scrollTop).toBe(900)
    act(() => vi.advanceTimersByTime(2000))
    expect(scroller.scrollTop).toBe(300)
    rect.mockRestore()
    expect(container.querySelector('[data-turn-key="k2"]')).toHaveTextContent("Collapse")
  })

  it("stops the glide when the reader scrolls", () => {
    vi.useFakeTimers()
    vi.stubGlobal("matchMedia", () => ({ matches: false }))
    const { container } = render(<Column turns={turnsOf(45)} />)
    const strip = container.querySelector<HTMLElement>("[data-turn-rail] > div")!
    const scroller = container.querySelector<HTMLElement>("[data-chat-column]")!.parentElement!
    scroller.scrollTop = 900
    const rect = vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      return this === strip ? new DOMRect(0, 0, 16, 450) : new DOMRect(0, this.getAttribute("data-turn-key") === "k2" ? 300 - scroller.scrollTop : 0, 0, 0)
    })
    fireEvent.click(strip, { clientY: 25 })
    act(() => vi.advanceTimersByTime(200))
    expect(scroller.scrollTop).toBeLessThan(900)
    fireEvent.wheel(scroller)
    const stopped = scroller.scrollTop
    expect(stopped).toBeGreaterThan(300)
    act(() => vi.advanceTimersByTime(2000))
    expect(scroller.scrollTop).toBe(stopped)
    rect.mockRestore()
  })

  it("leaves a wheel over its card to the card and passes one over its ticks to the column", () => {
    const { container } = render(<Column turns={turnsOf(5)} />)
    const strip = container.querySelector<HTMLElement>("[data-turn-rail] > div")!
    const scrollBy = vi.fn()
    container.querySelector("[data-chat-column]")!.parentElement!.scrollBy = scrollBy
    fireEvent.mouseMove(strip, { clientY: 0 })
    fireEvent.wheel(container.querySelector("[data-turn-rail-card] .gc-turn")!, { deltaY: 40 })
    expect(scrollBy).not.toHaveBeenCalled()
    fireEvent.wheel(strip, { deltaY: 40 })
    expect(scrollBy).toHaveBeenCalledTimes(1)
  })

  it("stays away from a short conversation", () => {
    const { container } = render(<Column turns={turnsOf(2)} />)
    expect(container.querySelector("[data-turn-rail]")).toBeNull()
  })
})

describe("ConversationColumn under the find bar", () => {
  const type = (query: string) => {
    fireEvent.keyDown(document.body, { key: "f", ctrlKey: true })
    fireEvent.change(screen.getByRole("textbox", { name: "Find in page" }), { target: { value: query } })
  }
  const press = (key: string) => fireEvent.keyDown(screen.getByRole("textbox", { name: "Find in page" }), { key })
  const position = () => screen.getByRole("status").textContent
  const openKeys = (container: HTMLElement) => [...container.querySelectorAll("[data-expanded='true']")].map((card) => card.parentElement?.getAttribute("data-turn-key"))
  const withNeedles = (count: number, ...at: number[]) => turnsOf(count).map((turn, index) => (at.includes(index) ? { ...turn, answer: "a big needle and a needle" } : turn))
  beforeEach(() => { vi.useFakeTimers() })

  it("opens a collapsed turn while its hit is shown, and collapses it again", () => {
    const { container } = render(<><Column turns={withNeedles(5, 1, 3)} /><FindBar /></>)
    type("needle")
    expect(position()).toBe("1 / 4")
    expect(openKeys(container)).toEqual(["k4"])
    act(() => { vi.advanceTimersByTime(300) })
    expect(openKeys(container)).toEqual(["k1", "k4"])
    press("Enter")
    expect(position()).toBe("2 / 4")
    expect(openKeys(container)).toEqual(["k1", "k4"])
    press("Enter")
    expect(position()).toBe("3 / 4")
    expect(openKeys(container)).toEqual(["k3", "k4"])
    press("Escape")
    expect(openKeys(container)).toEqual(["k4"])
  })

  it("leaves a turn open that was open before, or that the reader clicked into", () => {
    const { container } = render(<><Column turns={withNeedles(5, 1, 3)} /><FindBar /></>)
    fireEvent.click(screen.getByRole("button", { name: "Prompt 3" }))
    type("needle")
    press("Enter")
    fireEvent.pointerDown(container.querySelector("[data-turn-key='k1'] p")!)
    press("Enter")
    press("Enter")
    expect(position()).toBe("3 / 4")
    press("Escape")
    expect(openKeys(container)).toEqual(["k1", "k3", "k4"])
  })

  it("mounts a turn far above the window for its hit", () => {
    const { container } = render(<><Column turns={withNeedles(45, 2)} /><FindBar /></>)
    expect(container.querySelector("[data-turn-key='k2']")).toBeNull()
    type("big needle")
    expect(position()).toBe("1 / 1")
    act(() => { vi.advanceTimersByTime(300) })
    expect(openKeys(container)).toEqual(["k2", "k44"])
  })

  it("shows the hit of a turn it opens at once, though opened cards ease in", () => {
    // As the browser's own: text inside of anything transparent is not shown
    vi.spyOn(Element.prototype, "checkVisibility").mockImplementation(function (this: Element) {
      return getComputedStyle(this).opacity !== "0" && (this.parentElement?.checkVisibility() ?? true)
    })
    motionState.isOn = true
    MotionGlobalConfig.skipAnimations = false
    try {
      render(<><Column turns={withNeedles(5, 1, 3, 4)} /><FindBar /></>)
      type("needle")
      press("Enter")
      expect(position()).toMatch(/ \/ 6$/)
      const seen = [position()]
      for (let presses = 0; presses < 5; presses++) {
        press("Enter")
        seen.push(position())
      }
      expect(seen.map((shown) => shown?.split(" ")[0]).toSorted()).toEqual(["1", "2", "3", "4", "5", "6"])
    } finally {
      motionState.isOn = false
      MotionGlobalConfig.skipAnimations = true
    }
  })

  it("eases a turn in again for the reader once the bar has closed", () => {
    motionState.isOn = true
    MotionGlobalConfig.skipAnimations = false
    try {
      const { container } = render(<><Column turns={withNeedles(5, 1)} /><FindBar /></>)
      const easing = () => container.querySelector("[data-turn-key='k1'] [style*='opacity: 0']")
      type("needle")
      press("Enter")
      expect(openKeys(container)).toContain("k1")
      expect(easing()).toBeNull()
      press("Escape")
      expect(openKeys(container)).not.toContain("k1")
      fireEvent.click(screen.getByText("Prompt 1"))
      expect(openKeys(container)).toContain("k1")
      expect(easing()).not.toBeNull()
    } finally {
      motionState.isOn = false
      MotionGlobalConfig.skipAnimations = true
    }
  })

  it("holds the hit in view while the page around the opened turn settles, until the reader scrolls", () => {
    const { container } = render(<><Column turns={withNeedles(5, 1)} /><FindBar /></>)
    const scroller = container.firstElementChild as HTMLElement
    scroller.style.overflowY = "auto"
    const scrollBy = vi.fn()
    scroller.scrollBy = scrollBy
    vi.spyOn(scroller, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 100, 400))
    const place = vi.spyOn(Range.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 200, 10, 20))
    type("needle")
    press("Enter")
    expect(scrollBy).not.toHaveBeenCalled()
    place.mockReturnValue(new DOMRect(0, -300, 10, 20))
    act(() => { vi.advanceTimersByTime(20) })
    expect(scrollBy).toHaveBeenCalled()
    fireEvent.wheel(scroller)
    scrollBy.mockClear()
    act(() => { vi.advanceTimersByTime(200) })
    expect(scrollBy).not.toHaveBeenCalled()
  })

  it("steps on to the neighbours of a turn that opened without its hit", () => {
    const turns = withNeedles(6, 2, 4)
    // Searched as written, but shown otherwise, e.g. a formula
    const { container } = render(
      <>
        <ConversationColumn
          turns={turns}
          renderPreview={() => null}
          searchText={(turn) => turn.answer}
          renderBody={(turn) => <p>{turn.key === "k2" ? "formula" : turn.answer}</p>}
        />
        <FindBar />
      </>,
    )
    type("big needle")
    press("Enter")
    expect(openKeys(container)).toEqual(["k2", "k5"])
    expect(position()).toBe("1 / 2")
    act(() => { vi.advanceTimersByTime(300) })
    expect(position()).toBe("1 / 2")
    press("Enter")
    expect(openKeys(container)).toEqual(["k4", "k5"])
    expect(position()).toBe("2 / 2")
    press("Enter")
    expect(openKeys(container)).toEqual(["k2", "k5"])
  })

  it("leaves a turn in view open on closing, without scrolling", () => {
    const { container } = render(<><Column turns={withNeedles(5, 1)} /><FindBar /></>)
    type("needle")
    press("Enter")
    const scroller = container.firstElementChild!
    vi.spyOn(scroller, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 100, 100))
    vi.spyOn(container.querySelector("[data-turn-key='k1']")!, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 20, 100, 50))
    const scrollIntoView = vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {})
    const scrollTop = scroller.scrollTop
    press("Escape")
    expect(openKeys(container)).toEqual(["k1", "k4"])
    expect(scrollIntoView).not.toHaveBeenCalled()
    expect(scroller.scrollTop).toBe(scrollTop)
    // It is the reader's now: a later search does not collapse it
    type("Answer 4")
    press("Escape")
    expect(openKeys(container)).toEqual(["k1", "k4"])
  })

  it("leaves the turn open on closing in a hidden tab, which has no layout", () => {
    const { container } = render(<><Column turns={withNeedles(5, 1)} /><FindBar /></>)
    type("needle")
    press("Enter")
    vi.spyOn(container.firstElementChild!, "clientHeight", "get").mockReturnValue(0)
    press("Escape")
    expect(openKeys(container)).toEqual(["k1", "k4"])
  })

  it("collapses a turn out of view on closing and holds the turn being read in place", () => {
    const { container } = render(<><Column turns={withNeedles(5, 1)} /><FindBar /></>)
    type("needle")
    press("Enter")
    const scroller = container.firstElementChild!
    const isK1Open = () => openKeys(container).includes("k1")
    vi.spyOn(scroller, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 100, 100))
    for (const key of ["k0", "k1", "k2"]) vi.spyOn(container.querySelector(`[data-turn-key='${key}']`)!, "getBoundingClientRect").mockReturnValue(new DOMRect(0, -500, 100, 50))
    // 300 px of the turn above go as it collapses
    vi.spyOn(container.querySelector("[data-turn-key='k3']")!, "getBoundingClientRect").mockImplementation(() => new DOMRect(0, isK1Open() ? 20 : -280, 100, 50))
    scroller.scrollTop = 1000
    press("Escape")
    expect(openKeys(container)).toEqual(["k4"])
    expect(scroller.scrollTop).toBe(700)
  })
})
