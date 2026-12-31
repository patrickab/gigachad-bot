// A branch's diff with its notes: jumping between them and sending them as one review.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, render, waitFor, within } from "@testing-library/react"
import { ErrorText } from "@/components/ui/ErrorText"
import { sidebarTakeover, useOffersSidebar } from "@/components/ui/SidebarTakeover"
import { DiffSurface, type DiffReview } from "@/features/editor/diff/DiffSurface"
import { useBranchReview } from "@/features/editor/diff/useBranchDiff"
import { parsePatch } from "@/lib/diff"
import { useReviewNotes, type ReviewNote } from "@/features/editor/diff/review"

const PATCH = parsePatch("@@ -1,1 +1,2 @@\n+first\n+second")
const FILES = [{ path: "a.txt", status: "modified" as const, stamp: "1", added: 2, removed: 0, isTooLarge: false, patch: { lines: PATCH, failed: false, stamp: "1" } }]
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

beforeEach(() => {
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
    const noteIndex = [...document.querySelectorAll("[data-review-note]")].indexOf(this)
    const scrolled = document.querySelector('[aria-label="Diff"]')!.scrollTop
    return { top: noteIndex < 0 ? 0 : NOTE_TOPS[noteIndex]! - scrolled } as DOMRect
  })
})
afterEach(() => { vi.restoreAllMocks() })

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
