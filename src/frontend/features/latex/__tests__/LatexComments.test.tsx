// Comments on a built PDF: their source lines are found again in the saved file when they are sent.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { addComment, clearComments, commentsFor } from "@/components/content/passages/commentStore"
import { anchorAt, anchorOfLines } from "@/components/content/passages/passage"

const api = vi.hoisted(() => ({ loadFileViewerText: vi.fn<(path: string) => Promise<string>>(), findSynctexSource: vi.fn() }))
vi.mock("@/lib/client", () => api)
const passages = vi.hoisted(() => ({ onAdded: undefined as ((id: string, range: Range) => void) | undefined }))
vi.mock("@/components/content/passages/Passages", () => ({ Passages: ({ onAdded }: { onAdded: (id: string, range: Range) => void }) => { passages.onAdded = onAdded; return null } }))
vi.mock("@/components/content/pdf/pdfPassages", async (original) => ({ ...await original<object>(), pdfSpotsOf: () => [{ page: 3, x: 1, y: 1, word: "They" }, { page: 3, x: 9, y: 1, word: "far" }] }))

import { LatexComments } from "../LatexComments"

const FILE = "/p/main.tex"
const SOURCE = "intro\nThey jump very far.\nend\n"
const LONG = `They jump ${"very ".repeat(60)}far`

afterEach(() => clearComments("document:/p"))

async function sendAfter(saved: string | null) {
  if (saved === null) api.loadFileViewerText.mockRejectedValue(new Error("gone"))
  else api.loadFileViewerText.mockResolvedValue(saved)
  addComment("document:/p", {
    document: { key: FILE, name: FILE, isReadable: true }, anchor: anchorAt(LONG, 0, LONG.length), text: LONG,
    lines: { start: 2, end: 2 }, source: anchorOfLines(SOURCE, { start: 2, end: 2 })!, page: 3, note: "Give a number",
  })
  const submit = vi.fn(async (_message: string) => true)
  const saveUnsaved = vi.fn(async () => {})
  render(<LatexComments root={FILE} path={FILE} showPassage={() => {}} saveUnsaved={saveUnsaved} onNotice={() => {}} comments={{ recipient: "document:/p", submit, renderAsk: () => null }}>pdf</LatexComments>)
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
  await waitFor(() => expect(submit).toHaveBeenCalledOnce())
  expect(saveUnsaved.mock.invocationCallOrder[0]).toBeLessThan(api.loadFileViewerText.mock.invocationCallOrder.at(-1)!)
  await act(async () => {})
  return submit.mock.calls[0]![0]
}

it("names the lines the passage moved to", async () => {
  const message = await sendAfter("new\n".repeat(20) + SOURCE)
  expect(message).toContain("line 22")
  expect(message).toContain(" … ")
  expect(commentsFor("document:/p")).toEqual([])
})

it.each([["deleted", "intro\nend\n"], ["in a file that cannot be read", null]])("quotes a passage in full that is %s", async (_case, saved) => {
  const message = await sendAfter(saved)
  expect(message).toContain(LONG)
  expect(message).not.toContain("line 2:")
})

it.each([["names the source lines that hold the words", 2, { start: 2, end: 2 }], ["keeps page and quote when the PDF is older than the file", 1, null]])("a new comment %s", async (_case, line, lines) => {
  api.loadFileViewerText.mockResolvedValue(SOURCE)
  api.findSynctexSource.mockResolvedValue({ path: FILE, line, column: 0 })
  const quote = "They jump very far"
  render(<LatexComments root={FILE} path={FILE} showPassage={() => {}} saveUnsaved={async () => {}} onNotice={() => {}} comments={{ recipient: "document:/p", submit: async () => true, renderAsk: () => null }}>pdf</LatexComments>)
  act(() => addComment("document:/p", { document: { key: "pdf", name: "the PDF", isReadable: false }, anchor: anchorAt(quote, 0, quote.length), text: quote, lines: null, page: 3, note: "Why?" }))
  await act(async () => { passages.onAdded!(commentsFor("document:/p")[0]!.id, document.createRange()) })
  expect(commentsFor("document:/p")[0]).toMatchObject({ lines, page: 3, document: { isReadable: lines !== null } })
})
