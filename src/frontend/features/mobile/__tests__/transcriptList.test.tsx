// jsdom has no layout: every row counts as `ROW_HEIGHT_PX`, and scrolling sets `scrollTop` and fires the event.
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { stubFakeSocket } from "@/__tests__/fakeSocket"
import { liveThread, type ThreadItem } from "@/lib/client"
import { TranscriptItems, TranscriptList } from "../thread/TranscriptList"

const PAGE_SIZE = 200
const ITEM_COUNT = 500
const ROW_HEIGHT_PX = 100
const VIEWPORT_HEIGHT_PX = 800
/** Height the content gained by itself, as a loading image gives it. */
let grownHeightPx = 0

function transcriptOf(itemCount: number): ThreadItem[] {
  return Array.from({ length: itemCount }, (_, index) => ({ kind: "assistant", itemId: `item-${index}`, text: `item-${index}` }))
}

function showItems(threadId: string, itemCount: number) {
  const { store } = liveThread(threadId)
  const state = store.get()
  const transcript = { ...state.thread.transcript, items: transcriptOf(itemCount) }
  act(() => store.set({ ...state, thread: { ...state.thread, transcript } }))
}

function renderTranscript(threadId: string): HTMLElement {
  showItems(threadId, ITEM_COUNT)
  render(<TranscriptList threadId={threadId} />)
  return screen.getByRole("list", { name: "Transcript" }).parentElement!
}

/** The rows above the first screen are drawn over the next frames, the button above them last. */
async function pageDrawn() {
  await screen.findByRole("button", { name: /Show earlier/ })
}

async function openTranscript(threadId: string): Promise<HTMLElement> {
  const scroller = renderTranscript(threadId)
  await pageDrawn()
  return scroller
}

function scrollTo(scroller: HTMLElement, scrollTop: number) {
  scroller.scrollTop = scrollTop
  fireEvent.scroll(scroller)
}

function shownItems(): string[] {
  const rows = within(screen.getByRole("list", { name: "Transcript" })).getAllByRole("listitem")
  return rows.map((row) => row.textContent ?? "").filter((text) => text.startsWith("item-"))
}

beforeAll(() => {
  stubFakeSocket()
  vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})))
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(VIEWPORT_HEIGHT_PX)
  vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockImplementation(function (this: HTMLElement) {
    return this.querySelectorAll("li").length * ROW_HEIGHT_PX + grownHeightPx
  })
})

afterAll(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe("the phone's transcript window", () => {
  it("shows only the newest page while the reader is at the bottom", async () => {
    await openTranscript("at-bottom")
    showItems("at-bottom", ITEM_COUNT + 5)

    expect(shownItems()).toHaveLength(PAGE_SIZE)
    expect(shownItems()[0]).toBe("item-305")
  })

  it("keeps the first shown item and the scroll position while items arrive for a reader who scrolled up", async () => {
    const scroller = await openTranscript("scrolled-up")
    scrollTo(scroller, 0)
    showItems("scrolled-up", ITEM_COUNT + 5)

    expect(shownItems()[0]).toBe("item-300")
    expect(shownItems().at(-1)).toBe("item-504")
    expect(scroller.scrollTop).toBe(0)
  })

  it("keeps the first shown item after 'Show earlier', and the newest page again back at the bottom", async () => {
    const scroller = await openTranscript("earlier")
    scrollTo(scroller, 0)
    fireEvent.click(screen.getByRole("button", { name: /Show earlier/ }))
    expect(scroller.scrollTop).toBe(PAGE_SIZE * ROW_HEIGHT_PX)
    scrollTo(scroller, 0)
    showItems("earlier", ITEM_COUNT + 5)
    expect(shownItems()[0]).toBe("item-100")

    scrollTo(scroller, scroller.scrollHeight - VIEWPORT_HEIGHT_PX)
    expect(shownItems()).toHaveLength(PAGE_SIZE)
    expect(shownItems()[0]).toBe("item-305")
    expect(scroller.scrollTop).toBe(scroller.scrollHeight)

    showItems("earlier", ITEM_COUNT + 6)
    expect(shownItems()[0]).toBe("item-306")
  })

  it("keeps earlier items shown when steps grouped into few rows leave the reader at the bottom", () => {
    const steps: ThreadItem[] = Array.from({ length: ITEM_COUNT }, (_, index) => ({ kind: "reasoning", itemId: `step-${index}`, text: "" }))
    render(<TranscriptItems items={steps} streaming={null} isRunning={false} />)
    const scroller = screen.getByRole("list", { name: "Transcript" }).parentElement!
    fireEvent.click(screen.getByRole("button", { name: "Show earlier (300)" }))
    fireEvent.scroll(scroller)

    expect(screen.getByRole("button", { name: "Show earlier (100)" })).toBeInTheDocument()
  })

  it("shows the newest page when removed turns shorten the transcript to before the held item", async () => {
    const scroller = await openTranscript("shortened")
    scrollTo(scroller, 0)
    showItems("shortened", 250)

    expect(shownItems()[0]).toBe("item-50")
  })
})

describe("a transcript just opened", () => {
  const passFrames = (count: number) => {
    for (let frame = 0; frame < count; frame += 1) act(() => { vi.advanceTimersToNextFrame() })
  }

  beforeEach(() => { vi.useFakeTimers({ toFake: ["requestAnimationFrame", "cancelAnimationFrame"] }) })
  afterEach(() => {
    vi.useRealTimers()
    grownHeightPx = 0
  })

  it("first draws only the newest rows that fill the screen, then the whole page by itself", () => {
    const scroller = renderTranscript("just-opened")
    const firstRows = shownItems()
    expect(firstRows.length * ROW_HEIGHT_PX).toBeGreaterThanOrEqual(VIEWPORT_HEIGHT_PX)
    expect(firstRows.length).toBeLessThan(PAGE_SIZE / 4)
    expect(firstRows.at(-1)).toBe("item-499")

    passFrames(PAGE_SIZE)
    expect(shownItems()).toHaveLength(PAGE_SIZE)
    expect(shownItems()[0]).toBe("item-300")
    expect(scroller.scrollTop).toBe(scroller.scrollHeight)
  })

  it.each([
    { name: "without a scroll event", isScrollReported: false },
    { name: "before the event of an earlier scroll arrives", isScrollReported: true },
  ])("stays at the end when the content grows by itself $name", ({ name, isScrollReported }) => {
    const scroller = renderTranscript(`grown ${name}`)
    passFrames(4)
    // More than a screen: jsdom lets `scrollTop` stand at the full height, a screen below the real end
    grownHeightPx = 2 * VIEWPORT_HEIGHT_PX
    if (isScrollReported) fireEvent.scroll(scroller)

    passFrames(PAGE_SIZE)
    expect(shownItems()).toHaveLength(PAGE_SIZE)
    expect(scroller.scrollTop).toBe(scroller.scrollHeight)
    expect(screen.queryByRole("button", { name: "Go to the latest" })).not.toBeInTheDocument()
  })

  it("keeps the place of a reader who scrolls up before the page is complete, also while a message arrives", () => {
    const scroller = renderTranscript("scrolled-at-once")
    while (scroller.scrollHeight < 2 * VIEWPORT_HEIGHT_PX) passFrames(1)
    expect(shownItems().length).toBeLessThan(PAGE_SIZE)
    const readItem = shownItems()[0]
    scrollTo(scroller, 0)
    showItems("scrolled-at-once", ITEM_COUNT + 1)

    passFrames(PAGE_SIZE)
    expect(shownItems()[0]).toBe("item-300")
    expect(shownItems().at(-1)).toBe("item-500")
    const rowsAbove = 1 + shownItems().indexOf(readItem)
    expect(scroller.scrollTop).toBe(rowsAbove * ROW_HEIGHT_PX)
  })

  it("never pulls back a reader who scrolled up a little, within reach of the end", () => {
    const scroller = renderTranscript("scrolled-a-little")
    while (scroller.scrollHeight < 2 * VIEWPORT_HEIGHT_PX) passFrames(1)
    const distanceFromEnd = () => scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight
    scrollTo(scroller, scroller.scrollHeight - scroller.clientHeight - 20)

    // jsdom sends no scroll event for the place a step keeps
    for (let frame = 0; frame < PAGE_SIZE; frame += 1) {
      passFrames(1)
      fireEvent.scroll(scroller)
    }
    expect(shownItems()).toHaveLength(PAGE_SIZE)
    expect(distanceFromEnd()).toBe(20)
  })
})

describe("items not loaded yet", () => {
  it("asks for them at the start of the loaded ones, then shows a page of them and keeps the reader's place", async () => {
    const all = transcriptOf(ITEM_COUNT)
    const onLoadEarlier = vi.fn()
    const loaded = all.slice(ITEM_COUNT - 50)
    const { rerender } = render(<TranscriptItems items={loaded} streaming={null} isRunning={false} onLoadEarlier={onLoadEarlier} />)
    const scroller = screen.getByRole("list", { name: "Transcript" }).parentElement!
    await pageDrawn()
    expect(onLoadEarlier).not.toHaveBeenCalled()
    scrollTo(scroller, 1000)
    expect(onLoadEarlier).toHaveBeenCalledOnce()

    fireEvent.click(screen.getByRole("button", { name: "Show earlier" }))

    rerender(<TranscriptItems items={all} streaming={null} isRunning={false} />)
    expect(shownItems()).toHaveLength(50 + PAGE_SIZE)
    expect(shownItems()[0]).toBe(`item-${ITEM_COUNT - 50 - PAGE_SIZE}`)
    // Moved by the rows added above, so the row being read stays where it was
    expect(scroller.scrollTop).toBe(1000 + PAGE_SIZE * ROW_HEIGHT_PX)
  })

  it("loads one page per tap, also when everything loaded fits one page", async () => {
    const all = transcriptOf(PAGE_SIZE)
    const onLoadEarlier = vi.fn()
    const list = (items: typeof all) => <TranscriptItems items={items} streaming={null} isRunning={false} onLoadEarlier={onLoadEarlier} />
    const { rerender } = render(list(all.slice(50)))
    await pageDrawn()

    fireEvent.click(screen.getByRole("button", { name: "Show earlier" }))
    rerender(list(all))
    expect(shownItems()).toHaveLength(PAGE_SIZE)
    expect(onLoadEarlier).toHaveBeenCalledOnce()
  })

  it("changes nothing for a reader who scrolled up when they arrive unasked", async () => {
    const all = transcriptOf(ITEM_COUNT)
    const { rerender } = render(<TranscriptItems items={all.slice(ITEM_COUNT - 50)} streaming={null} isRunning={false} onLoadEarlier={vi.fn()} />)
    const scroller = screen.getByRole("list", { name: "Transcript" }).parentElement!
    await pageDrawn()
    scrollTo(scroller, 1000)

    rerender(<TranscriptItems items={all} streaming={null} isRunning={false} />)
    expect(shownItems()).toHaveLength(50)
    expect(shownItems()[0]).toBe(`item-${ITEM_COUNT - 50}`)
    expect(scroller.scrollTop).toBe(1000)
  })
})

describe("scrolling up to the top of the shown items", () => {
  let reachTop: () => void

  beforeAll(() => {
    vi.stubGlobal("IntersectionObserver", class {
      constructor(callback: (entries: { isIntersecting: boolean }[]) => void) { reachTop = () => act(() => callback([{ isIntersecting: true }])) }
      observe() {}
      disconnect() {}
    })
  })

  it("shows the page before them at the same place, but none to a reader at the bottom", async () => {
    render(<TranscriptItems items={transcriptOf(ITEM_COUNT)} streaming={null} isRunning={false} />)
    await pageDrawn()
    const scroller = screen.getByRole("list", { name: "Transcript" }).parentElement!
    reachTop()
    expect(shownItems()).toHaveLength(PAGE_SIZE)

    scrollTo(scroller, 300)
    reachTop()
    expect(shownItems()).toHaveLength(2 * PAGE_SIZE)
    expect(scroller.scrollTop).toBe(300 + PAGE_SIZE * ROW_HEIGHT_PX)
  })
})
