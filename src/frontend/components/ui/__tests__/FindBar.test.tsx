import { act, fireEvent, render, screen } from "@testing-library/react"
import { useLayoutEffect, useRef } from "react"
import { flushSync } from "react-dom"
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest"
import { FindBar } from "@/components/ui/FindBar"
import { useEventListener } from "@/hooks/useEventListener"
import { MAIN_OPENED_EVENT, CAMERA_REVEAL_EVENT, findInPage as findHits, firstHitInView, MAX_HITS, registerFoldingColumn, revealHit } from "@/lib/findInPage"

// jsdom lays nothing out
beforeAll(() => { Range.prototype.getBoundingClientRect ??= () => new DOMRect() })
afterEach(() => { vi.restoreAllMocks() })

/** The hits of a page without conversations. */
const findInPage = (query: string) => findHits(query) as Range[]
const texts = (query: string) => findInPage(query).map(String)

describe("findInPage", () => {
  it("matches across inline markup but not across blocks", () => {
    render(<div><p>one <b>Two</b> three</p><p>four</p></div>)
    expect(texts("one two  THREE")).toEqual(["one Two three"])
    expect(texts("three four")).toEqual([])
    expect(texts("threefour")).toEqual([])
  })

  it("takes the query literally and skips inert text", () => {
    render(<div><p>a.b axb (c</p><p inert>a.b</p></div>)
    expect(texts("a.b")).toEqual(["a.b"])
    expect(texts("(c")).toEqual(["(c"])
    expect(texts("  ")).toEqual([])
    expect(texts("\uFFFC")).toEqual([])
  })

  it("reads a line break as a space", () => {
    render(<div><span>neural</span><br /><span>networks</span></div>)
    expect(texts("neural networks")).toHaveLength(1)
    expect(texts("neuralnetworks")).toEqual([])
  })

  it("keeps the hits on screen when there are too many", () => {
    render(<div>{Array.from({ length: 1500 }, (_, line) => <p key={line} data-line={line}>e</p>)}</div>)
    // Lines of 20px, read from line 1200 on
    vi.spyOn(Range.prototype, "getBoundingClientRect").mockImplementation(function (this: Range) {
      const line = Number(this.startContainer.parentElement?.dataset.line)
      return new DOMRect(0, (line - 1200) * 20, 10, 20)
    })
    const hits = findInPage("e")
    expect(hits).toHaveLength(MAX_HITS)
    expect(hits[firstHitInView(hits)].startContainer.parentElement?.dataset.line).toBe("1200")
  })

  it("measures few hits of a long text", () => {
    render(<pre>{"e\n".repeat(20_000)}</pre>)
    // Lines of 20px, read from line 15000 on
    const measure = vi.spyOn(Range.prototype, "getBoundingClientRect").mockImplementation(function (this: Range) {
      return new DOMRect(0, (this.startOffset / 2 - 15_000) * 20, 10, (this.endOffset - this.startOffset) * 20)
    })
    const hits = findInPage("e")
    expect(hits[firstHitInView(hits)].startOffset).toBe(30_000)
    expect(measure.mock.calls.length).toBeLessThan(50)
  })

  it("reveals a hit behind what floats over a padded end", () => {
    render(<div data-testid="scroller" style={{ overflowY: "auto", paddingBottom: 160 }}>word</div>)
    const scroller = screen.getByTestId("scroller")
    scroller.getBoundingClientRect = () => new DOMRect(0, 0, 100, 600)
    const scrollBy = vi.fn()
    scroller.scrollBy = scrollBy
    const [hit] = findInPage("word")
    hit.getBoundingClientRect = () => new DOMRect(0, 400, 10, 20)
    revealHit(hit)
    expect(scrollBy).not.toHaveBeenCalled()
    hit.getBoundingClientRect = () => new DOMRect(0, 500, 10, 20)
    revealHit(hit)
    expect(scrollBy).toHaveBeenCalledWith({ top: 290, behavior: "instant" })
    // Behind the bar, which covers the top 108px
    hit.getBoundingClientRect = () => new DOMRect(0, 89, 10, 20)
    revealHit(hit, 108)
    expect(scrollBy).toHaveBeenLastCalledWith({ top: -175, behavior: "instant" })
  })

  it("hands a hit outside a camera's view to the camera, and scrolls for where it will be", () => {
    render(<div data-testid="scroller" style={{ overflowX: "auto", overflowY: "auto" }}><div data-testid="surface" style={{ overflowX: "hidden", overflowY: "hidden" }}>word</div></div>)
    const scroller = screen.getByTestId("scroller")
    const surface = screen.getByTestId("surface")
    scroller.getBoundingClientRect = () => new DOMRect(0, 0, 400, 600)
    surface.getBoundingClientRect = () => new DOMRect(0, 100, 400, 200)
    scroller.scrollBy = vi.fn()
    const shifts: unknown[] = []
    surface.addEventListener(CAMERA_REVEAL_EVENT, (event) => { event.preventDefault(); shifts.push(event.detail) })
    const [hit] = findInPage("word")
    hit.getBoundingClientRect = () => new DOMRect(1000, 890, 20, 20)
    revealHit(hit)
    hit.getBoundingClientRect = () => new DOMRect(10, 110, 20, 20)
    revealHit(hit)
    expect(shifts).toEqual([{ x: -810, y: -700 }, { x: 0, y: 0 }])
    expect(scroller.scrollBy).not.toHaveBeenCalled()
  })

  it("scrolls a box that clips only sideways", () => {
    render(<div data-testid="box" style={{ overflowX: "hidden", overflowY: "auto" }}>word</div>)
    const box = screen.getByTestId("box")
    box.getBoundingClientRect = () => new DOMRect(0, 0, 100, 200)
    box.scrollBy = vi.fn()
    const [hit] = findInPage("word")
    hit.getBoundingClientRect = () => new DOMRect(0, 490, 10, 20)
    revealHit(hit)
    expect(box.scrollBy).toHaveBeenCalledWith({ top: 400, behavior: "instant" })
  })

  it("searches only an open modal", () => {
    render(<div><p>word</p><div role="dialog" aria-modal="true">word</div></div>)
    expect(texts("word")).toHaveLength(1)
  })
})

describe("FindBar", () => {
  const pressFind = (target: Element = document.body) => fireEvent.keyDown(target, { key: "f", ctrlKey: true })
  const input = () => screen.getByRole("textbox", { name: "Find in page" })

  it("opens on Ctrl+F, steps with wrapping and returns the focus on Escape", () => {
    render(<div><button>start</button><p>cat, cat and cat</p><FindBar /></div>)
    const button = screen.getByText("start")
    button.focus()
    expect(pressFind(button)).toBe(false)
    expect(document.activeElement).toBe(input())
    fireEvent.change(input(), { target: { value: "cat" } })
    expect(screen.getByRole("status").textContent).toBe("1 / 3")
    fireEvent.keyDown(input(), { key: "Enter", shiftKey: true })
    expect(screen.getByRole("status").textContent).toBe("3 / 3")
    fireEvent.keyDown(input(), { key: "Enter" })
    expect(screen.getByRole("status").textContent).toBe("1 / 3")
    fireEvent.keyDown(input(), { key: "Escape" })
    expect(screen.queryByRole("search")).toBeNull()
    expect(document.activeElement).toBe(button)
  })

  it("reveals the first hit of a selection clear of the bar it opens", () => {
    render(<div><div data-testid="scroller" style={{ overflowY: "auto" }}>word</div><FindBar /></div>)
    const scroller = screen.getByTestId("scroller")
    const scrollBy = vi.fn()
    scroller.scrollBy = scrollBy
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      return this.matches("[data-find-bar]") ? new DOMRect(0, 60, 100, 40) : new DOMRect(0, 0, 100, 600)
    })
    vi.spyOn(Range.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 70, 10, 20))
    window.getSelection()?.selectAllChildren(scroller)
    pressFind()
    expect(screen.getByRole("status").textContent).toBe("1 / 1")
    expect(scrollBy).toHaveBeenCalledWith({ top: 80 - (108 + 600) / 2, behavior: "instant" })
    window.getSelection()?.removeAllRanges()
  })

  it("keeps Enter from a dialog that takes it wherever the focus is", () => {
    const confirm = vi.fn()
    function Dialog() {
      useEventListener("window", "keydown", (event) => { if (event.key === "Enter") confirm() }, { capture: true })
      return null
    }
    const page = (isAsking: boolean) => <div>{isAsking && <Dialog />}<p>cat cat</p><FindBar /></div>
    const { rerender } = render(page(false))
    rerender(page(true))
    pressFind()
    fireEvent.change(input(), { target: { value: "cat" } })
    fireEvent.keyDown(input(), { key: "Enter" })
    expect(confirm).not.toHaveBeenCalled()
    expect(screen.getByRole("status").textContent).toBe("2 / 2")
  })

  it("takes Ctrl+F from a notebook that claims it", () => {
    const openNotebookSearch = vi.fn()
    function Notebook() {
      useEventListener("window", "keydown", (event) => { event.preventDefault(); event.stopPropagation(); openNotebookSearch() }, { capture: true })
      return <textarea aria-label="cell" />
    }
    const page = (hasNotebook: boolean) => <div>{hasNotebook && <Notebook />}<FindBar /></div>
    const { rerender } = render(page(false))
    rerender(page(true))
    pressFind(screen.getByLabelText("cell"))
    expect(openNotebookSearch).not.toHaveBeenCalled()
    expect(document.activeElement).toBe(input())
  })

  it("keeps the shown hit while its text is written on", async () => {
    render(<div><p data-testid="reply">cat cat</p><FindBar /></div>)
    const text = screen.getByTestId("reply").firstChild!
    pressFind()
    fireEvent.change(input(), { target: { value: "cat" } })
    fireEvent.keyDown(input(), { key: "Enter" })
    text.nodeValue = "cat cat cat"
    await act(() => new Promise((resolve) => setTimeout(resolve, 300)))
    expect(screen.getByRole("status").textContent).toBe("2 / 3")
    // Stepped before the refresh
    text.nodeValue = "cat cat cat cat"
    fireEvent.keyDown(input(), { key: "Enter" })
    expect(screen.getByRole("status").textContent).toBe("3 / 4")
  })

  it("leaves the focus where the user went on working", () => {
    render(<div><button>start</button><textarea aria-label="note" /><FindBar /></div>)
    screen.getByText("start").focus()
    pressFind()
    const note = screen.getByLabelText("note")
    note.focus()
    fireEvent.keyDown(note, { key: "Escape" })
    expect(screen.queryByRole("search")).toBeNull()
    expect(document.activeElement).toBe(note)
  })

  it("leaves the key to a terminal", () => {
    render(<div><div data-owns-keys><textarea aria-label="shell" /></div><FindBar /></div>)
    expect(pressFind(screen.getByLabelText("shell"))).toBe(true)
    expect(screen.queryByRole("search")).toBeNull()
  })

  it("follows a changing page", async () => {
    const page = (text: string) => <div><p>{text}</p><FindBar /></div>
    const { rerender } = render(page("cat"))
    pressFind()
    fireEvent.change(input(), { target: { value: "cat" } })
    rerender(page("cat cat"))
    await act(() => new Promise((resolve) => setTimeout(resolve, 300)))
    expect(screen.getByRole("status").textContent).toBe("1 / 2")
  })
})

describe("areas", () => {
  const status = () => screen.getByRole("status").textContent
  const input = () => screen.getByRole("textbox", { name: "Find in page" })
  const find = (text: string) => {
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "f", ctrlKey: true })
    fireEvent.change(input(), { target: { value: text } })
  }
  const page = (hasSidebar = true) => (
    <div>
      {hasSidebar && <aside data-find-area data-testid="sidebar">cat cat <button>session</button></aside>}
      <main data-testid="main">cat <input aria-label="message" /></main>
      <aside data-find-area data-testid="panel"><p>cat cat cat</p></aside>
      <div data-testid="menu">menu</div>
      <FindBar />
    </div>
  )
  /** jsdom has no layout: the sidebar, the main area and the panel side by side. */
  const layOut = () => {
    const boxes: Record<string, DOMRect> = { sidebar: new DOMRect(20, 14, 240, 700), main: new DOMRect(280, 0, 600, 734), panel: new DOMRect(900, 14, 300, 700) }
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      return boxes[this.getAttribute("data-testid") ?? ""] ?? new DOMRect()
    })
  }

  it("searches the main area until another is pressed, and takes the word there", () => {
    render(page())
    find("cat")
    expect(status()).toBe("1 / 1")
    fireEvent.pointerDown(screen.getByText("session"))
    expect(status()).toBe("1 / 2")
    fireEvent.pointerDown(screen.getByTestId("menu"))
    expect(status()).toBe("1 / 2")
    fireEvent.pointerDown(screen.getByTestId("main"))
    expect(status()).toBe("1 / 1")
  })

  it("stays in the main area pressed while a sidebar was closed, once that is back", () => {
    render(page())
    const sidebar = screen.getByTestId("sidebar")
    fireEvent.pointerDown(screen.getByText("session"))
    sidebar.inert = true
    sidebar.setAttribute("inert", "")
    fireEvent.pointerDown(screen.getByTestId("main"))
    sidebar.inert = false
    sidebar.removeAttribute("inert")
    find("cat")
    expect(status()).toBe("1 / 1")
  })

  it("folds a turn back only after the commit in which an area focused itself", async () => {
    const SelfFocusing = () => {
      const ref = useRef<HTMLButtonElement>(null)
      useLayoutEffect(() => { ref.current?.focus() }, [])
      return <aside data-find-area>cat cat cat cat <button ref={ref}>opened</button></aside>
    }
    const { rerender } = render(page())
    const release = vi.fn(() => flushSync(() => {}))
    const unregister = registerFoldingColumn(screen.getByTestId("main"), { foldedTurns: () => [{ key: "a", text: "needle", isMounted: false }], unfold: () => {}, release })
    find("needle")
    fireEvent.keyDown(input(), { key: "Enter" })
    fireEvent.change(input(), { target: { value: "needle" } })
    const logged = vi.spyOn(console, "error").mockImplementation(() => {})
    await act(async () => { rerender(<>{page()}<SelfFocusing /></>) })
    expect(release).toHaveBeenCalled()
    expect(logged).not.toHaveBeenCalled()
    unregister()
  })

  it("returns to the area before a modal that was pressed", () => {
    const modal = (isOpen: boolean) => <>{page()}{isOpen && <div aria-modal="true" data-find-area data-testid="modal">cat cat cat cat</div>}</>
    const { rerender } = render(modal(false))
    fireEvent.pointerDown(screen.getByText("session"))
    rerender(modal(true))
    fireEvent.pointerDown(screen.getByTestId("modal"))
    rerender(modal(false))
    find("cat")
    expect(status()).toBe("1 / 2")
  })

  it("does not scroll a pressed area before the first step", () => {
    render(page())
    const panel = screen.getByTestId("panel")
    panel.style.overflowY = "auto"
    panel.scrollBy = vi.fn()
    vi.spyOn(Range.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 5000, 10, 20))
    find("cat")
    fireEvent.pointerDown(panel)
    expect(status()).toBe("1 / 3")
    expect(panel.scrollBy).not.toHaveBeenCalled()
    fireEvent.keyDown(input(), { key: "Enter" })
    expect(status()).toBe("1 / 3")
    expect(panel.scrollBy).toHaveBeenCalled()
    fireEvent.keyDown(input(), { key: "Enter" })
    expect(status()).toBe("2 / 3")
  })

  it.each([
    ["scrolled out of its window", 0, "6 / 12"],
    ["or covered by the bar", 490, "8 / 12"],
  ])("starts in a pressed area at the first hit the reader sees, not at one %s", (_case, barBottom, expected) => {
    render(<div><main>dog</main><section data-find-area data-testid="window"><div data-testid="scroller" style={{ overflowY: "auto" }}>{Array.from({ length: 12 }, (_, row) => <p key={row} data-row={row}>cat</p>)}</div></section><FindBar /></div>)
    const scroller = screen.getByTestId("scroller")
    scroller.scrollBy = vi.fn()
    // Rows of 50px in a window from 400 to 700, scrolled by 250: rows 5 to 10 show
    vi.spyOn(Range.prototype, "getBoundingClientRect").mockImplementation(function (this: Range) {
      const row = Number(this.startContainer.parentElement?.dataset.row)
      return new DOMRect(0, 400 + row * 50 - 250, 10, 20)
    })
    find("cat")
    const bar = screen.getByRole("search")
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      return this === bar ? new DOMRect(0, barBottom - 40, 300, 40) : this === scroller ? new DOMRect(0, 400, 300, 300) : new DOMRect()
    })
    fireEvent.pointerDown(scroller)
    expect(status()).toBe(expected)
    // It is in view, so the first step goes on to the next one, which is too
    fireEvent.keyDown(input(), { key: "Enter" })
    expect(status()).toBe(`${Number.parseInt(expected) + 1} / 12`)
    expect(scroller.scrollBy).not.toHaveBeenCalled()
  })

  it("goes to a clipped hit on the first step when none is in view", () => {
    render(<div><main>dog</main><section data-find-area data-testid="window" style={{ overflowY: "auto" }}><p>cat</p><p>cat</p></section><FindBar /></div>)
    const box = screen.getByTestId("window")
    box.scrollBy = vi.fn()
    // Inside the browser's window, above the box that clips it
    vi.spyOn(Range.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 200, 10, 20))
    box.getBoundingClientRect = () => new DOMRect(0, 400, 300, 300)
    find("cat")
    fireEvent.pointerDown(box)
    expect(box.scrollBy).not.toHaveBeenCalled()
    fireEvent.keyDown(input(), { key: "Enter" })
    expect(status()).toBe("1 / 2")
    expect(box.scrollBy).toHaveBeenCalled()
  })

  it("moves with Ctrl+arrow in the bar only, and lies at the top of its area", () => {
    layOut()
    render(page())
    find("cat")
    const bar = screen.getByRole("search")
    expect(bar.getAttribute("style")).toBeNull()
    fireEvent.keyDown(input(), { key: "ArrowRight", ctrlKey: true })
    expect(status()).toBe("1 / 3")
    expect([bar.style.left, bar.style.top, bar.style.width]).toEqual(["1050px", "60px", "284px"])
    fireEvent.keyDown(input(), { key: "ArrowRight", ctrlKey: true })
    expect(status()).toBe("1 / 3")
    fireEvent.keyDown(input(), { key: "ArrowLeft", ctrlKey: true })
    fireEvent.keyDown(input(), { key: "ArrowLeft", ctrlKey: true })
    expect(status()).toBe("1 / 2")
    expect(document.activeElement).toBe(input())
    fireEvent.keyDown(screen.getByLabelText("message"), { key: "ArrowRight", ctrlKey: true })
    expect(status()).toBe("1 / 2")
  })

  it("follows the focus, and is back in the main area once its own is gone", async () => {
    const { rerender } = render(page())
    await act(async () => screen.getByText("session").focus())
    find("cat")
    expect(status()).toBe("1 / 2")
    await act(async () => screen.getByLabelText("message").focus())
    expect(status()).toBe("1 / 1")
    fireEvent.pointerDown(screen.getByTestId("sidebar"))
    rerender(page(false))
    await act(() => new Promise((resolve) => setTimeout(resolve, 300)))
    expect(status()).toBe("1 / 1")
  })

  it("goes on in the main area once something is opened in a tab", () => {
    render(page())
    fireEvent.pointerDown(screen.getByText("session"))
    find("cat")
    expect(status()).toBe("1 / 2")
    act(() => { window.dispatchEvent(new Event(MAIN_OPENED_EVENT)) })
    expect(status()).toBe("1 / 1")
  })

  it("paints the hits of every area, the current one in its own only", () => {
    const painted = new Map<string, Set<Range>>()
    vi.stubGlobal("Highlight", class extends Set<Range> { constructor(...ranges: Range[]) { super(ranges) } })
    vi.stubGlobal("CSS", { escape: (text: string) => text, highlights: painted })
    render(page())
    find("cat")
    expect(painted.get("find-in-page")?.size).toBe(6)
    fireEvent.pointerDown(screen.getByTestId("panel"))
    expect(painted.get("find-in-page")?.size).toBe(6)
    const [current] = painted.get("find-in-page-current") ?? []
    expect(screen.getByTestId("panel").contains(current.startContainer)).toBe(true)
    fireEvent.keyDown(input(), { key: "Escape" })
    expect(painted.size).toBe(0)
    vi.unstubAllGlobals()
  })
})

describe("folded turns", () => {
  it("are searched as the text their markdown shows", () => {
    const { container } = render(<div><p>needle</p></div>)
    const text = "# Title\n\nA **big** `needle` in [a link](https://needle.test)\n\n- one\n- two"
    const unregister = registerFoldingColumn(container.firstElementChild!, { foldedTurns: () => [{ key: "a", text, isMounted: false }], unfold: () => {}, release: () => {} })
    expect(findHits("needle").map((hit) => ("key" in hit ? hit.key : "page"))).toEqual(["a", "page"])
    expect(findHits("big needle in a link")).toHaveLength(1)
    expect(findHits("one two")).toEqual([])
    unregister()
    expect(findHits("needle")).toHaveLength(1)
  })
})
