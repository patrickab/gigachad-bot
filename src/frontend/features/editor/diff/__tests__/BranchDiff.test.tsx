// A branch's diff: the layout it is drawn in, when the rest of a long one is drawn, jumps to what is not drawn yet,
// which file the list marks as current, how cheaply and how far the list follows it, and its notes sent as one review.
import { createRef, type ComponentProps } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, waitFor, within } from "@testing-library/react"
import { isSidebarBeside } from "@/components/ui/center"
import type { Collapse } from "@/components/ui/Collapse"
import { ErrorText } from "@/components/ui/ErrorText"
import { sidebarTakeover, useOffersSidebar } from "@/components/ui/SidebarTakeover"
import { DiffSurface, type DiffReview } from "@/features/editor/diff/DiffSurface"
import { ChangedFiles } from "@/features/editor/diff/diffTree"
import { useBranchReview } from "@/features/editor/diff/useBranchDiff"
import { parsePatch } from "@/lib/diff"
import { revealHit } from "@/lib/findInPage"
import { useReviewNotes, type ReviewNote } from "@/features/editor/diff/review"

// Every row of the file list renders one `Collapse`, named after the row
const renderedRows = vi.hoisted((): string[] => [])
vi.mock("@/components/ui/Collapse", async (importOriginal) => {
  const actual = await importOriginal<{ Collapse: typeof Collapse }>()
  return {
    ...actual,
    Collapse: (props: ComponentProps<typeof Collapse>) => {
      const row = props["aria-label"]?.match(/^(.*) contents$/)?.[1]
      if (row) renderedRows.push(row)
      return <actual.Collapse {...props} />
    },
  }
})

const PATCH = parsePatch("@@ -1,1 +1,2 @@\n+first\n+second")
const FILES = [{ path: "a.txt", status: "modified" as const, stamp: "1", added: 2, removed: 0, isTooLarge: false, patch: { lines: PATCH, failed: false, stamp: "1" } }]
/** The columns lines were drawn in since `document.body` was observed, also of lines replaced since. */
function drawnColumns(observer: MutationObserver): Set<string | undefined> {
  const added = observer.takeRecords().flatMap((record) => [...record.addedNodes]).filter((node) => node instanceof HTMLElement)
  return new Set(added.flatMap((element) => [...element.querySelectorAll<HTMLElement>("[data-diff-code]")].map((code) => code.dataset.column)))
}

/** Too long for the first draw. */
const LONG_PATCH = parsePatch(["@@ -0,0 +1,600 @@", ...Array.from({ length: 600 }, (_, index) => `+line ${index + 1}`)].join("\n"))
const LONG_DIFF = ["long.txt", "last.txt"].map((path) => ({ ...FILES[0]!, path, patch: { lines: LONG_PATCH, failed: false, stamp: "1" } }))
const LONG_REVIEW_PATCHES = Object.fromEntries(LONG_DIFF.map((file) => [file.path, file.patch]))

/** Where the two notes start in the unscrolled diff, jsdom lays nothing out. */
const NOTE_TOPS = [200, 500]

function note(line: number, text: string): ReviewNote {
  return { id: text, path: "a.txt", side: "new", line, lineText: text, quote: [text], selectedText: "", comment: `about ${text}` }
}

const review: DiffReview = {
  notesByPath: new Map([["a.txt", [note(1, "first"), note(2, "second")]]]),
  draft: null,
  setDraft: () => {},
  actions: { startDraft: () => {}, saveDraft: () => {}, cancelDraft: () => {}, removeNote: () => {} },
  patches: { "a.txt": FILES[0]!.patch },
}

/** Its two columns differ between the layouts. */
const replacedLineReview: DiffReview = {
  ...review,
  patches: { "a.txt": { ...FILES[0]!.patch, lines: parsePatch("@@ -1,1 +1,1 @@\n-before\n+after") } },
}

beforeEach(() => {
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    const noteIndex = [...document.querySelectorAll("[data-review-note]")].indexOf(this)
    const scrolled = document.querySelector('[aria-label="Diff"]')!.scrollTop
    return { top: noteIndex < 0 ? 0 : NOTE_TOPS[noteIndex]! - scrolled } as DOMRect
  })
})
afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
  isSidebarBeside.set(false)
})

function SendableDiff({ send }: { send: (text: string) => Promise<void> }) {
  const sendable = useBranchReview(useReviewNotes("task"), FILES, { send, canSend: true })
  return <>
    <DiffSurface files={FILES} root="task" review={sendable} />
    <button type="button" onClick={() => void sendable.send()}>Send review</button>
    <ErrorText>{sendable.sendError}</ErrorText>
  </>
}

function DiffBesideSidebar({ isShown }: { isShown: boolean }) {
  useOffersSidebar()
  return <DiffSurface files={FILES} root="task" review={review} isShown={isShown} />
}

describe("a branch's diff", () => {
  it.each([
    ["wide", 1400, ["old", "new"]],
    ["narrow", 900, ["unified"]],
  ])("draws a %s pane's lines in their layout from the first draw", (_, width, columns) => {
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(width)
    const observer = new MutationObserver(() => {})
    observer.observe(document.body, { childList: true, subtree: true })
    render(<DiffSurface files={FILES} root="task" review={replacedLineReview} />)
    expect(drawnColumns(observer)).toEqual(new Set(columns))
  })

  it("keeps a wide pane's split lines while the pane is hidden and measures 0", () => {
    const resizeListeners = new Map<Element, () => void>()
    vi.stubGlobal("ResizeObserver", class {
      constructor(private readonly onResize: () => void) {}
      observe(element: Element) { resizeListeners.set(element, this.onResize) }
      unobserve() {}
      disconnect() {}
    })
    const clientWidth = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(1400)
    const observer = new MutationObserver(() => {})
    observer.observe(document.body, { childList: true, subtree: true })
    const view = render(<DiffSurface files={FILES} root="task" review={replacedLineReview} />)
    expect(drawnColumns(observer)).toEqual(new Set(["old", "new"]))

    clientWidth.mockReturnValue(0)
    act(() => resizeListeners.get(view.getByRole("region", { name: "Diff" }))!())
    expect(drawnColumns(observer)).toEqual(new Set())
  })

  describe("longer than a pane", () => {
    const notesByPath = new Map([["last.txt", [{ ...note(600, "line 600"), path: "last.txt" }]]])
    const renderLongDiff = () => render(<DiffSurface files={LONG_DIFF} root="task" review={{ ...review, notesByPath, patches: LONG_REVIEW_PATCHES }} />)

    it("draws the rest by itself", async () => {
      const view = renderLongDiff()
      expect(view.queryByRole("region", { name: "Diff for last.txt" })).toBeNull()
      expect(await view.findByRole("region", { name: "Diff for last.txt" })).toHaveTextContent("line 600")
    })

    it("draws the rest right after the first lines beside a sidebar at rest", () => {
      vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "requestAnimationFrame", "cancelAnimationFrame"] })
      isSidebarBeside.set(true)
      const view = renderLongDiff()
      expect(view.getByText("line 1")).toBeInTheDocument()
      expect(view.queryByRole("region", { name: "Diff for last.txt" })).toBeNull()

      act(() => { vi.advanceTimersToNextFrame() })
      act(() => { vi.advanceTimersByTime(1) })
      expect(view.getByRole("region", { name: "Diff for last.txt" })).toHaveTextContent("line 600")
    })

    it("waits with the rest while the pane's width changes from frame to frame", () => {
      vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "requestAnimationFrame", "cancelAnimationFrame"] })
      let paneWidth = 900
      vi.mocked(HTMLElement.prototype.getBoundingClientRect).mockImplementation(() => ({ top: 0, width: paneWidth }) as DOMRect)
      const view = renderLongDiff()
      for (let frame = 0; frame < 20; frame++) {
        paneWidth += 10
        act(() => { vi.advanceTimersToNextFrame() })
      }
      expect(view.queryByRole("region", { name: "Diff for last.txt" })).toBeNull()

      act(() => { vi.runAllTimers() })
      expect(view.getByRole("region", { name: "Diff for last.txt" })).toHaveTextContent("line 600")
    })

    it("jumps to a file not drawn yet", () => {
      const lastFileTop = 9000
      vi.mocked(HTMLElement.prototype.getBoundingClientRect).mockImplementation(function (this: HTMLElement) {
        return { top: this.ariaLabel === "Diff for last.txt" ? lastFileTop : 0 } as DOMRect
      })
      const view = renderLongDiff()
      fireEvent.click(view.getByRole("button", { name: /^last\.txt/ }))
      expect(view.getByRole("region", { name: "Diff" }).scrollTop).toBe(lastFileTop)
    })

    it("jumps to a note not drawn yet", () => {
      const view = renderLongDiff()
      const diff = view.getByRole("region", { name: "Diff" })
      Object.defineProperty(diff, "scrollTop", { writable: true, value: 0 })
      expect(view.queryByText("about line 600")).toBeNull()
      fireEvent.keyDown(diff, { key: "ArrowRight" })
      expect(view.getByText("about line 600")).toBeInTheDocument()
      expect(diff.scrollTop).toBeGreaterThan(0)
    })
  })

  describe("marks as current in the file list", () => {
    const PANE_HEIGHT = 400
    const DIFF_HEIGHT = 2100
    /** Where the files start in the unscrolled diff; neither the first nor the last reaches the middle of the pane. */
    const FILE_TOPS = { "first.txt": 0, "short.txt": 100, "long.txt": 150, "last.txt": 2000 }
    const files = Object.keys(FILE_TOPS).map((path) => ({ ...FILES[0]!, path }))
    const patches = Object.fromEntries(files.map((file) => [file.path, file.patch]))
    const notesByPath = new Map([["long.txt", [{ ...note(1, "first"), path: "long.txt" }]]])
    const NOTE_TOP = 900

    function renderFiles() {
      vi.useFakeTimers({ toFake: ["requestAnimationFrame", "cancelAnimationFrame", "performance"] })
      vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(PANE_HEIGHT)
      vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockReturnValue(DIFF_HEIGHT)
      vi.mocked(HTMLElement.prototype.getBoundingClientRect).mockImplementation(function (this: HTMLElement) {
        const scrolled = document.querySelector('[aria-label="Diff"]')!.scrollTop
        const fileTop = FILE_TOPS[this.ariaLabel?.replace("Diff for ", "") as keyof typeof FILE_TOPS]
        const top = this.hasAttribute("data-review-note") ? NOTE_TOP : fileTop
        return { top: top === undefined ? 0 : top - scrolled } as DOMRect
      })
      const view = render(<DiffSurface files={files} root="task" review={{ ...review, notesByPath, patches }} />)
      const diff = view.getByRole("region", { name: "Diff" })
      const list = within(view.getByRole("navigation", { name: "Changed files" }))
      const nextFrame = () => act(() => { vi.advanceTimersToNextFrame() })
      return {
        diff,
        nextFrame,
        choose: (path: string) => fireEvent.click(list.getByRole("button", { name: new RegExp(`^${path}`) })),
        scrollTo: (top: number) => {
          diff.scrollTop = top
          fireEvent.scroll(diff)
          nextFrame()
        },
        current: () => list.getAllByRole("button").find((button) => button.getAttribute("aria-current") === "page")?.textContent,
      }
    }

    it("the file at the middle of the pane, the first at the start and the last at the end", () => {
      const { scrollTo, current } = renderFiles()
      const end = DIFF_HEIGHT - PANE_HEIGHT
      const expected = [[1, "long.txt"], [end - 2, "long.txt"], [end, "last.txt"], [end - 2, "long.txt"], [0, "first.txt"]] as const
      for (const [top, path] of expected) {
        scrollTo(top)
        expect(current(), `scrolled to ${top}`).toContain(path)
      }
    })

    it("a chosen short file, until the user scrolls", () => {
      const { diff, choose, scrollTo, current } = renderFiles()
      choose("short.txt")
      expect(current()).toContain("short.txt")
      scrollTo(diff.scrollTop)
      expect(current()).toContain("short.txt")
      // A click in the diff, then patches that load above
      fireEvent.pointerDown(diff)
      fireEvent.pointerUp(diff)
      scrollTo(diff.scrollTop + 50)
      expect(current()).toContain("short.txt")

      fireEvent.wheel(diff, { deltaY: 50 })
      scrollTo(diff.scrollTop + 50)
      expect(current()).toContain("long.txt")
    })

    it("a chosen short file after a glide the user interrupts, until he scrolls", () => {
      vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }))
      const { diff, nextFrame, choose, scrollTo, current } = renderFiles()
      choose("short.txt")
      for (let frame = 0; frame < 5; frame++) nextFrame()
      const interruptedAt = diff.scrollTop
      expect(interruptedAt).toBeGreaterThan(0)
      expect(interruptedAt).toBeLessThan(FILE_TOPS["short.txt"])

      fireEvent.pointerDown(diff)
      scrollTo(interruptedAt)
      expect(current()).toContain("short.txt")
      scrollTo(interruptedAt + 50)
      expect(current()).toContain("long.txt")
    })

    it("the file at the middle of the pane after the find bar reveals a hit", () => {
      const { diff, nextFrame, choose, current } = renderFiles()
      choose("short.txt")
      diff.style.overflowY = "auto"
      diff.scrollBy = () => {
        diff.scrollTop += 50
        fireEvent.scroll(diff)
      }
      const hit = document.createRange()
      hit.selectNodeContents(within(diff).getByRole("region", { name: "Diff for long.txt" }))
      hit.getBoundingClientRect = () => new DOMRect(0, -500, 10, 20)
      revealHit(hit)
      nextFrame()
      expect(current()).toContain("long.txt")
    })

    it("the file at the middle of the pane after a jump to a note", () => {
      const { diff, choose, scrollTo, current } = renderFiles()
      choose("short.txt")
      fireEvent.keyDown(diff, { key: "ArrowRight" })
      scrollTo(diff.scrollTop)
      expect(current()).toContain("long.txt")
    })
  })

  it("renders only the former and the new current row of the file list, with their folders", () => {
    const files = ["one/a.txt", "one/b.txt", "two/c.txt", "three/d.txt"].map((path) => ({ ...FILES[0]!, path }))
    const patches = Object.fromEntries(files.map((file) => [file.path, file.patch]))
    const view = render(<DiffSurface files={files} root="task" review={{ ...review, patches }} />)
    const list = within(view.getByRole("navigation", { name: "Changed files" }))
    renderedRows.length = 0

    fireEvent.click(list.getByRole("button", { name: /^c\.txt/ }))
    expect(new Set(renderedRows)).toEqual(new Set(["one", "a.txt", "two", "c.txt"]))
  })

  it("keeps the current file a quarter of the list's height from its edge, but not while the list is filtered", () => {
    const ROW_HEIGHT = 24
    const ROW_TOPS: Record<string, number> = { "5.txt": 900, "7.txt": 1500 }
    const files = Array.from({ length: 8 }, (_, index) => ({ ...FILES[0]!, path: `${index}.txt` }))
    const scroller = createRef<HTMLDivElement>()
    const notesByPath = new Map<string, ReviewNote[]>()
    const onSelect = () => {}
    const list = (activePath: string) => <nav>
      <div ref={scroller}>
        <ChangedFiles files={files} activePath={activePath} onSelect={onSelect} root="task" notesByPath={notesByPath} scrollerRef={scroller} />
      </div>
    </nav>
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(400)
    vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockReturnValue(2100)
    vi.mocked(HTMLElement.prototype.getBoundingClientRect).mockImplementation(function (this: HTMLElement) {
      if (this.getAttribute("aria-current") !== "page") return { top: 0 } as DOMRect
      const top = (ROW_TOPS[this.textContent!.match(/^\d\.txt/)![0]] ?? 0) - scroller.current!.scrollTop
      return { top, bottom: top + ROW_HEIGHT } as DOMRect
    })
    const view = render(list("0.txt"))

    view.rerender(list("5.txt"))
    const quarterAboveBottomEdge = ROW_TOPS["5.txt"]! + ROW_HEIGHT - 300
    expect(scroller.current!.scrollTop).toBe(quarterAboveBottomEdge)

    fireEvent.change(view.getByRole("textbox", { name: "Filter changed files" }), { target: { value: "txt" } })
    view.rerender(list("7.txt"))
    expect(scroller.current!.scrollTop).toBe(quarterAboveBottomEdge)
  })

  it("gives the sidebar back once it no longer shows, although still mounted", async () => {
    const view = render(<DiffBesideSidebar isShown />)
    expect(sidebarTakeover.get()).not.toBeNull()
    view.rerender(<DiffBesideSidebar isShown={false} />)
    await waitFor(() => expect(sidebarTakeover.get()).toBeNull())
    expect(view.getByRole("region", { name: "Diff" })).toBeInTheDocument()
  })

  it("jumps between notes with the arrow keys, not while typing a comment", () => {
    const draft = { anchor: note(2, "second"), noteId: "second", comment: "about second" }
    const view = render(<DiffSurface files={FILES} root="task" review={review} />)
    const diff = view.getByRole("region", { name: "Diff" })
    Object.defineProperty(diff, "scrollTop", { writable: true, value: 0 })

    fireEvent.keyDown(diff, { key: "ArrowRight" })
    const firstNoteOffset = diff.scrollTop
    fireEvent.keyDown(diff, { key: "ArrowRight" })
    expect(diff.scrollTop - firstNoteOffset).toBe(NOTE_TOPS[1]! - NOTE_TOPS[0]!)
    fireEvent.keyDown(diff, { key: "ArrowLeft" })
    expect(diff.scrollTop).toBe(firstNoteOffset)

    view.rerender(<DiffSurface files={FILES} root="task" review={{ ...review, draft }} />)
    fireEvent.keyDown(within(diff).getByRole("textbox"), { key: "ArrowRight" })
    expect(diff.scrollTop).toBe(firstNoteOffset)
  })

  it("sends its notes as one review and keeps them when sending fails", async () => {
    localStorage.setItem("diff-review:task", JSON.stringify([note(1, "first"), note(2, "second")]))
    const send = vi.fn<(text: string) => Promise<void>>().mockRejectedValueOnce(new Error("Agent is busy")).mockResolvedValue()
    const view = render(<SendableDiff send={send} />)

    fireEvent.click(view.getByRole("button", { name: "Send review" }))
    expect(await view.findByRole("alert")).toHaveTextContent("Agent is busy")
    expect(view.getByText("about first")).toBeVisible()

    fireEvent.click(view.getByRole("button", { name: "Send review" }))
    await waitFor(() => expect(view.queryByText("about first")).toBeNull())
    expect(send.mock.lastCall![0]).toContain("`a.txt:1`")
    expect(send.mock.lastCall![0]).toContain("about second")
  })
})
