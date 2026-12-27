/** ConversationColumn: windowing, keyboard focus, the clip under the top bar and column resizing, on jsdom without layout. */
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { NO_TOP_BAR_FIT, TopBarFitContext } from "@/components/ui/top-bar/TopBarFit"
import { KeyScope } from "@/contexts/KeyScope"
import { ConversationColumn, TURN_PAGE_SIZE, type ConversationReveal, type ConversationTurn } from "../ConversationColumn"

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
  // jsdom has none, and a reveal scrolls to its turn
  beforeEach(() => { Element.prototype.scrollIntoView = vi.fn() })
  afterEach(() => { Reflect.deleteProperty(Element.prototype, "scrollIntoView") })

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
      clipPath: "inset(0 max(0px, calc((100% - calc(min(100%, 960px) - 24px)) / 2)) round var(--gc-turn-radius) var(--gc-turn-radius) 0 0)",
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
    const stored = new Map<string, string>()
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => { stored.set(key, value) },
      removeItem: (key: string) => { stored.delete(key) },
    })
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
