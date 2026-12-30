// @vitest-environment jsdom
// Tests the Markdown editor: edits of its page and of its source are stored by themselves, merged with what others write.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { MarkdownEditor } from "@/features/editor/MarkdownEditor"
import { saveOpenDocument } from "@/features/editor/openDocuments"
import { ApiError } from "@/lib/client"

// `follow` reports a change of the shown file, `refuseReads` keeps the editor from reading it
const mocks = vi.hoisted(() => ({
  write: vi.fn(), takePastes: vi.fn(), disk: "", areReadsRefused: false, follow: () => {}, edit: (_next: string) => {},
}))
vi.mock("@/lib/client", async (original) => ({
  ...await original<object>(),
  writeRootFile: mocks.write,
  syncCursorReady: async () => {},
  loadFileViewerText: async () => {
    if (mocks.areReadsRefused) throw new Error("offline")
    return mocks.disk
  },
}))
vi.mock("@/features/editor/clipboardPaste", async (original) => ({ ...await original<object>(), storePastedImages: mocks.takePastes }))
vi.mock("@/hooks/useFollowFiles", () => ({
  useFollowFiles: ([path]: string[], onChange: (path: string) => void) => { mocks.follow = () => onChange(path) },
}))
vi.mock("@/features/editor/InsertVisual", () => ({
  InsertVisual: ({ onDiagram }: { onDiagram: (path: string) => void }) => <button onClick={() => onDiagram("a.diagram.md")}>Insert</button>,
  loadDiagram: async () => "```mermaid\nA\n```",
}))
vi.mock("@/features/editor/NeovimEditor", () => ({ NeovimEditor: () => { throw new Error("Markdown needs no terminal") }, useNeovimTerminal: () => { throw new Error("Markdown needs no terminal") } }))
vi.mock("@/components/content/LaTeXMarkdown", () => ({
  LaTeXMarkdown: ({ content, onContentChange }: { content: string; onContentChange: (next: string) => void }) => {
    mocks.edit = onContentChange
    return <div data-testid="preview">{content}</div>
  },
}))

/** A write the test answers: `store` puts `text` on disk, `refuse` leaves the disk alone. */
function heldWrite() {
  const answer = Promise.withResolvers<string>()
  mocks.write.mockReturnValueOnce(answer.promise)
  return {
    store: (text: string) => act(async () => { mocks.disk = text; answer.resolve(text) }),
    refuse: (cause: Error) => act(async () => answer.reject(cause)),
  }
}

const editorOf = (path: string) => <MarkdownEditor key={path} path={path} projectSlug={null} />

async function openEditor() {
  mocks.disk = "text"
  const view = render(editorOf("/a.md"))
  await screen.findByTestId("preview")
  return view
}

const edit = (next: string) => act(async () => mocks.edit(next))
const preview = () => screen.getByTestId("preview")
const source = () => screen.getByRole("textbox", { name: "Markdown source" })
const press = (name: string) => act(async () => fireEvent.click(screen.getByRole("button", { name })))
const type = (text: string) => fireEvent.change(source(), { target: { value: text } })
const pauseTyping = () => act(async () => { await vi.advanceTimersByTimeAsync(1000) })

beforeEach(() => { mocks.write.mockReset(); mocks.areReadsRefused = false })
afterEach(() => { vi.useRealTimers() })

it("sends a preview edit with the text it was made from and shows what was stored", async () => {
  await openEditor()
  const write = heldWrite()
  await edit("text, edited")
  expect(mocks.write.mock.calls).toEqual([["/a.md", "text, edited", "text"]])
  await write.store("agent\ntext, edited")
  expect(preview()).toHaveTextContent("agent text, edited")
})

it("keeps edits made before the first is answered, one write at a time", async () => {
  await openEditor()
  const [first, second, third] = [heldWrite(), heldWrite(), heldWrite()]
  await act(async () => { mocks.edit("one"); mocks.edit("one two") })
  expect(mocks.write.mock.calls).toEqual([["/a.md", "one", "text"]])

  // The echo of the first write must not take the second edit away from the third
  await first.store("one")
  await act(async () => mocks.follow())
  expect(preview()).toHaveTextContent("one two")
  await edit("one two three")
  await second.store("one two")
  await third.store("one two three")
  expect(mocks.write.mock.calls.slice(1)).toEqual([["/a.md", "one two", "one"], ["/a.md", "one two three", "one two"]])
  expect(preview()).toHaveTextContent("one two three")
})

it("goes on from the stored text while the editor cannot follow the file, then shows the file's text again", async () => {
  await openEditor()
  mocks.areReadsRefused = true
  const write = heldWrite()
  await edit("one")
  await write.store("agent\none")
  expect(preview()).toHaveTextContent("agent one")

  heldWrite()
  await edit("agent\none two")
  expect(mocks.write).toHaveBeenLastCalledWith("/a.md", "agent\none two", "agent\none")
})

it("shows the text from before the edit when the file comes back to it", async () => {
  await openEditor()
  const write = heldWrite()
  await edit("one")
  await write.store("one")
  await act(async () => { mocks.disk = "text"; mocks.follow() })
  expect(preview()).toHaveTextContent("text")
})

it("sends an edit made on top of a failed one over the text both were made from", async () => {
  await openEditor()
  const [first, second] = [heldWrite(), heldWrite()]
  await act(async () => { mocks.edit("first"); mocks.edit("first second") })
  await first.refuse(new Error("disk full"))
  expect(screen.getByRole("status")).toHaveTextContent("disk full")
  expect(mocks.write).toHaveBeenLastCalledWith("/a.md", "first second", "text")
  await second.store("first second")
  expect(screen.getByRole("status")).toBeEmptyDOMElement()
})

it("shows and edits another file's own text while an edit of the previous file is unanswered", async () => {
  const { rerender } = await openEditor()
  heldWrite()
  await edit("text, edited")

  mocks.disk = "other"
  rerender(editorOf("/b.md"))
  expect(await screen.findByTestId("preview")).toHaveTextContent("other")

  heldWrite()
  await edit("other, edited")
  expect(mocks.write).toHaveBeenLastCalledWith("/b.md", "other, edited", "other")
})

it("says that an edit was refused and goes back to what the file holds", async () => {
  await openEditor()
  const write = heldWrite()
  await edit("mine")
  mocks.disk = "theirs"
  await write.refuse(new ApiError("The file changed on disk", 409))
  expect(screen.getByRole("status")).toHaveTextContent(/changed on disk.*edit was not saved/)
  expect(preview()).toHaveTextContent("theirs")

  heldWrite()
  await edit("theirs, mine")
  expect(mocks.write).toHaveBeenLastCalledWith("/a.md", "theirs, mine", "theirs")
})

it("shows what an agent writes to the file", async () => {
  await openEditor()
  mocks.disk = "written by the agent"
  await act(async () => mocks.follow())
  expect(preview()).toHaveTextContent("written by the agent")
})

it("stores typed source in a typing pause, over the text it was made from", async () => {
  await openEditor()
  await press("Show the source")
  vi.useFakeTimers()
  mocks.write.mockImplementation(async (_path, next) => { mocks.disk = next; return next })
  type("text one")
  mocks.disk = "text\nagent"
  await act(async () => mocks.follow())
  type("text one two")
  expect(source()).toHaveValue("text one two")
  await pauseTyping()
  expect(mocks.write.mock.calls).toEqual([["/a.md", "text one two", "text"]])
})

it("keeps refused source text and stores it only when asked", async () => {
  await openEditor()
  await press("Show the source")
  vi.useFakeTimers()
  mocks.write.mockRejectedValueOnce(new ApiError("The file changed on disk", 409))
  type("mine")
  mocks.disk = "theirs"
  await pauseTyping()
  expect(screen.getByRole("status")).toHaveTextContent(/changed on disk/)

  type("mine, more")
  await pauseTyping()
  expect(source()).toHaveValue("mine, more")
  expect(mocks.write).toHaveBeenCalledTimes(1)

  mocks.write.mockResolvedValue("mine, more")
  await act(async () => { fireEvent.keyDown(source(), { key: "s", ctrlKey: true }) })
  expect(mocks.write).toHaveBeenLastCalledWith("/a.md", "mine, more", "theirs")
  expect(screen.getByRole("status")).toBeEmptyDOMElement()
})

it("stores typed source before the page shows, the document moves or the editor closes", async () => {
  const view = await openEditor()
  mocks.write.mockImplementation(async (_path, next) => { mocks.disk = next; return next })
  await press("Show the source")
  type("one")
  await press("Show the page")
  expect(preview()).toHaveTextContent("one")
  expect(mocks.write).toHaveBeenLastCalledWith("/a.md", "one", "text")

  await press("Show the source")
  type("two")
  await act(async () => { expect(await saveOpenDocument("/a.md")).toBe(true) })
  expect(mocks.write).toHaveBeenLastCalledWith("/a.md", "two", "one")

  type("three")
  await act(async () => view.unmount())
  expect(mocks.write).toHaveBeenLastCalledWith("/a.md", "three", "two")
})

it("inserts a diagram below the cursor in the source and at the end of the page", async () => {
  await openEditor()
  mocks.write.mockImplementation(async (_path, next) => { mocks.disk = next; return next })
  await press("Insert")
  expect(mocks.write).toHaveBeenLastCalledWith("/a.md", "text\n\n```mermaid\nA\n```\n", "text")

  await press("Show the source")
  await act(async () => { (source() as HTMLTextAreaElement).setSelectionRange(0, 0) })
  await press("Insert")
  expect(source()).toHaveValue("text\n\n```mermaid\nA\n```\n\n\n```mermaid\nA\n```\n")
})

/** The source view with a typed text that was refused over `theirs`. */
async function openRefused() {
  const view = await openEditor()
  await press("Show the source")
  vi.useFakeTimers()
  mocks.write.mockRejectedValueOnce(new ApiError("The file changed on disk", 409))
  type("mine")
  mocks.disk = "theirs"
  await pauseTyping()
  return view
}

it("does not store text typed while a write was being refused", async () => {
  await openEditor()
  await press("Show the source")
  vi.useFakeTimers()
  const write = heldWrite()
  type("mine")
  await pauseTyping()
  type("mine!")
  mocks.disk = "theirs"
  await write.refuse(new ApiError("The file changed on disk", 409))
  await pauseTyping()
  expect(mocks.write).toHaveBeenCalledTimes(1)
  expect(source()).toHaveValue("mine!")
})

it("never replaces the other text by showing the page, moving the document or closing", async () => {
  const view = await openRefused()
  await press("Show the page")
  expect(source()).toHaveValue("mine")
  await act(async () => { expect(await saveOpenDocument("/a.md")).toBe(false) })
  await act(async () => view.unmount())
  expect(mocks.write).toHaveBeenCalledTimes(1)
})

it("saves once after the last key", async () => {
  await openEditor()
  await press("Show the source")
  vi.useFakeTimers()
  mocks.write.mockImplementation(async (_path, next) => { mocks.disk = next; return next })
  for (const text of ["a", "ab", "abc"]) {
    type(text)
    await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  }
  expect(mocks.write).not.toHaveBeenCalled()
  await pauseTyping()
  expect(mocks.write.mock.calls).toEqual([["/a.md", "abc", "text"]])
})

it("does not bring back typed text that a change from elsewhere replaced", async () => {
  await openEditor()
  await press("Show the source")
  vi.useFakeTimers()
  type("text!")
  type("text")
  mocks.disk = "theirs"
  await act(async () => mocks.follow())
  await pauseTyping()
  expect(source()).toHaveValue("theirs")
  expect(mocks.write).not.toHaveBeenCalled()
})

it("shows what others wrote during an edit that was taken back", async () => {
  await openEditor()
  await press("Show the source")
  vi.useFakeTimers()
  type("text!")
  mocks.disk = "text\n\nagent"
  await act(async () => mocks.follow())
  type("text")
  await pauseTyping()
  expect(source()).toHaveValue("text\n\nagent")
  expect(mocks.write).not.toHaveBeenCalled()
})

it("keeps the caret in place when a change from elsewhere is shown", async () => {
  await openEditor()
  await press("Show the source")
  const textarea = source() as HTMLTextAreaElement
  textarea.setSelectionRange(2, 2)
  mocks.disk = "agent\ntext"
  await act(async () => mocks.follow())
  expect([textarea.value, textarea.selectionStart]).toEqual(["agent\ntext", "agent\nte".length])
})

it("stores typed text at the new path after a rename", async () => {
  const editorAt = (path: string) => <MarkdownEditor path={path} projectSlug={null} />
  mocks.disk = "text"
  const { rerender } = render(editorAt("/a.md"))
  await screen.findByTestId("preview")
  mocks.write.mockImplementation(async (_path, next) => { mocks.disk = next; return next })
  await press("Show the source")
  vi.useFakeTimers()
  type("mine")
  rerender(editorAt("/b.md"))
  await pauseTyping()
  expect(source()).toHaveValue("mine")
  expect(mocks.write.mock.calls).toEqual([["/b.md", "mine", "text"]])
})

it("takes a pasted image once after a rename, for the new path", async () => {
  mocks.disk = "text"
  mocks.takePastes.mockClear()
  const editorAt = (path: string) => <MarkdownEditor path={path} projectSlug={null} />
  const { rerender } = render(editorAt("/a.md"))
  await screen.findByTestId("preview")
  await press("Show the source")
  rerender(editorAt("/b.md"))
  expect(mocks.takePastes).toHaveBeenCalledTimes(1)
  const documentPath = mocks.takePastes.mock.calls[0][1]
  expect(documentPath()).toBe("/b.md")
})
