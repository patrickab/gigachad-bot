// A branch's diff: the layout it is drawn in, when the rest of a long one is drawn, jumps to what is not drawn yet,
// and its notes sent as one review.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, waitFor, within } from "@testing-library/react"
import { isSidebarBeside } from "@/components/ui/center"
import { ErrorText } from "@/components/ui/ErrorText"
import { sidebarTakeover, useOffersSidebar } from "@/components/ui/SidebarTakeover"
import { DiffSurface, type DiffReview } from "@/features/editor/diff/DiffSurface"
import { useBranchReview } from "@/features/editor/diff/useBranchDiff"
import { parsePatch } from "@/lib/diff"
import { useReviewNotes, type ReviewNote } from "@/features/editor/diff/review"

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
