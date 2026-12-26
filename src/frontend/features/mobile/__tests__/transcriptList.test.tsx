// The window of items the phone's transcript shows, on the thread's real live store with a backend that never answers.
// jsdom has no layout: every row counts as `ROW_HEIGHT_PX`, and scrolling sets `scrollTop` and fires the event.
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest"
import { liveThread, type ThreadItem } from "@/lib/client"
import { TranscriptItems, TranscriptList } from "../thread/TranscriptList"

const PAGE_SIZE = 200
const ITEM_COUNT = 500
const ROW_HEIGHT_PX = 100
const VIEWPORT_HEIGHT_PX = 800

class SilentSocket {
  static OPEN = 1
  readyState = 0
  send() {}
  close() {}
}

function transcriptOf(itemCount: number): ThreadItem[] {
  return Array.from({ length: itemCount }, (_, index) => ({ kind: "assistant", itemId: `item-${index}`, text: `item-${index}` }))
}

function showItems(threadId: string, itemCount: number) {
  const { store } = liveThread(threadId)
  const state = store.get()
  const transcript = { ...state.thread.transcript, items: transcriptOf(itemCount) }
  act(() => store.set({ ...state, thread: { ...state.thread, transcript } }))
}

function openTranscript(threadId: string): HTMLElement {
  showItems(threadId, ITEM_COUNT)
  render(<TranscriptList threadId={threadId} />)
  return screen.getByRole("list", { name: "Transcript" }).parentElement!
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
  vi.stubGlobal("WebSocket", SilentSocket)
  vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>(() => {})))
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(VIEWPORT_HEIGHT_PX)
  vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockImplementation(function (this: HTMLElement) {
    return this.querySelectorAll("li").length * ROW_HEIGHT_PX
  })
})

afterAll(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe("the phone's transcript window", () => {
  it("shows only the newest page while the reader is at the bottom", () => {
    openTranscript("at-bottom")
    showItems("at-bottom", ITEM_COUNT + 5)

    expect(shownItems()).toHaveLength(PAGE_SIZE)
    expect(shownItems()[0]).toBe("item-305")
  })

  it("keeps the first shown item and the scroll position while items arrive for a reader who scrolled up", () => {
    const scroller = openTranscript("scrolled-up")
    scrollTo(scroller, 0)
    showItems("scrolled-up", ITEM_COUNT + 5)

    expect(shownItems()[0]).toBe("item-300")
    expect(shownItems().at(-1)).toBe("item-504")
    expect(scroller.scrollTop).toBe(0)
  })

  it("keeps the first shown item after 'Show earlier', and the newest page again back at the bottom", () => {
    const scroller = openTranscript("earlier")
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

  it("shows the newest page when removed turns shorten the transcript to before the held item", () => {
    const scroller = openTranscript("shortened")
    scrollTo(scroller, 0)
    showItems("shortened", 250)

    expect(shownItems()[0]).toBe("item-50")
  })
})

describe("items not loaded yet", () => {
  it("asks for them at the start of the loaded ones, then shows a page of them and keeps the reader's place", () => {
    const all = transcriptOf(ITEM_COUNT)
    const onLoadEarlier = vi.fn()
    const loaded = all.slice(ITEM_COUNT - 50)
    const { rerender } = render(<TranscriptItems items={loaded} streaming={null} isRunning={false} onLoadEarlier={onLoadEarlier} />)
    const scroller = screen.getByRole("list", { name: "Transcript" }).parentElement!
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

  it("loads one page per tap, also when everything loaded fits one page", () => {
    const all = transcriptOf(PAGE_SIZE)
    const onLoadEarlier = vi.fn()
    const list = (items: typeof all) => <TranscriptItems items={items} streaming={null} isRunning={false} onLoadEarlier={onLoadEarlier} />
    const { rerender } = render(list(all.slice(50)))

    fireEvent.click(screen.getByRole("button", { name: "Show earlier" }))
    rerender(list(all))
    expect(shownItems()).toHaveLength(PAGE_SIZE)
    expect(onLoadEarlier).toHaveBeenCalledOnce()
  })

  it("changes nothing for a reader who scrolled up when they arrive unasked", () => {
    const all = transcriptOf(ITEM_COUNT)
    const { rerender } = render(<TranscriptItems items={all.slice(ITEM_COUNT - 50)} streaming={null} isRunning={false} onLoadEarlier={vi.fn()} />)
    const scroller = screen.getByRole("list", { name: "Transcript" }).parentElement!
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

  it("shows the page before them at the same place, but none to a reader at the bottom", () => {
    render(<TranscriptItems items={transcriptOf(ITEM_COUNT)} streaming={null} isRunning={false} />)
    const scroller = screen.getByRole("list", { name: "Transcript" }).parentElement!
    reachTop()
    expect(shownItems()).toHaveLength(PAGE_SIZE)

    scrollTo(scroller, 300)
    reachTop()
    expect(shownItems()).toHaveLength(2 * PAGE_SIZE)
    expect(scroller.scrollTop).toBe(300 + PAGE_SIZE * ROW_HEIGHT_PX)
  })
})
