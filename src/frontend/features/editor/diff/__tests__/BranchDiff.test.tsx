import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, within } from "@testing-library/react"
import { BranchDiff, type BranchDiffReview } from "@/features/editor/diff/BranchDiff"
import { parsePatch } from "@/lib/diff"
import type { ReviewNote } from "@/features/editor/diff/review"

const PATCH = parsePatch("@@ -1,1 +1,2 @@\n+first\n+second")
const FILES = [{ path: "a.txt", status: "modified" as const, stamp: "1", added: 2, removed: 0, isTooLarge: false, patch: { lines: PATCH, failed: false, stamp: "1" } }]
/** Where the two notes start in the unscrolled diff, jsdom lays nothing out. */
const NOTE_TOPS = [200, 500]

function note(line: number, text: string): ReviewNote {
  return { id: text, path: "a.txt", side: "new", line, lineText: text, quote: [text], selectedText: "", comment: `about ${text}` }
}

const review: BranchDiffReview = {
  notesByPath: new Map([["a.txt", [note(1, "first"), note(2, "second")]]]),
  draft: null,
  setDraft: () => {},
  actions: { startDraft: () => {}, saveDraft: () => {}, cancelDraft: () => {}, removeNote: () => {} },
  patches: { "a.txt": FILES[0]!.patch },
}

beforeEach(() => {
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    const noteIndex = [...document.querySelectorAll("[data-review-note]")].indexOf(this)
    const scrolled = document.querySelector('[aria-label="Diff"]')!.scrollTop
    return { top: noteIndex < 0 ? 0 : NOTE_TOPS[noteIndex]! - scrolled } as DOMRect
  })
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe("BranchDiff", () => {
  it("jumps between notes with the arrow keys, not while typing a comment", () => {
    const draft = { anchor: note(2, "second"), noteId: "second", comment: "about second" }
    const view = render(<BranchDiff files={FILES} root="task" review={review} />)
    const diff = view.getByRole("region", { name: "Diff" })
    Object.defineProperty(diff, "scrollTop", { writable: true, value: 0 })

    fireEvent.keyDown(diff, { key: "ArrowRight" })
    const firstNoteOffset = diff.scrollTop
    fireEvent.keyDown(diff, { key: "ArrowRight" })
    expect(diff.scrollTop - firstNoteOffset).toBe(NOTE_TOPS[1]! - NOTE_TOPS[0]!)
    fireEvent.keyDown(diff, { key: "ArrowLeft" })
    expect(diff.scrollTop).toBe(firstNoteOffset)

    view.rerender(<BranchDiff files={FILES} root="task" review={{ ...review, draft }} />)
    fireEvent.keyDown(within(diff).getByRole("textbox"), { key: "ArrowRight" })
    expect(diff.scrollTop).toBe(firstNoteOffset)
  })
})
