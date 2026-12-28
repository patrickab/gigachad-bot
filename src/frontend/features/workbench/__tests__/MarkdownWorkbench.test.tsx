// @vitest-environment jsdom
// Tests the Markdown workbench through its rendered pane.
import { act, cleanup, render, screen } from "@testing-library/react"
import { useState, type ReactNode } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { WorkbenchPane } from "@/features/workbench/Workbench"
import type { WorkbenchNoticeChannel } from "@/features/workbench/useWorkbenchNotice"
import { MarkdownWorkbench } from "@/features/workbench/MarkdownWorkbench"
import { ApiError } from "@/lib/client"

// `follow` shows the workbench what the file holds, as a followed change or `refresh` does
const mocks = vi.hoisted(() => ({ write: vi.fn(), disk: "", refresh: () => {}, follow: () => {}, edit: (_next: string) => {} }))
vi.mock("@/lib/client", async (original) => ({ ...await original<object>(), writeRootFile: mocks.write }))
vi.mock("@/contexts/ProjectContext", () => ({ useDisplayName: () => () => null }))
vi.mock("@/features/workbench/Workbench", () => ({
  Workbench: function FakeWorkbench({ renderPane, notices }: { renderPane: (pane: WorkbenchPane) => ReactNode; notices: WorkbenchNoticeChannel }) {
    const [text, setText] = useState(mocks.disk)
    mocks.follow = () => setText(mocks.disk)
    const pane = { layout: { top: 0, bottom: 0, width: 1, height: 1 }, text, unsaved: null, editUnsaved: () => false, loadError: null, refresh: async () => mocks.refresh(), showPassage: () => {}, saveUnsaved: async () => {}, comments: { recipient: "document:/a.md", submit: async () => true, renderAsk: () => null } }
    return <>{renderPane(pane as unknown as WorkbenchPane)}<div role="status">{notices.notice}</div></>
  },
}))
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

function workbenchOf(path: string) {
  const props = { path, projectSlug: null, onNavigate: () => {} }
  return <MarkdownWorkbench {...props as unknown as Parameters<typeof MarkdownWorkbench>[0]} />
}

function openWorkbench() {
  mocks.disk = "text"
  mocks.refresh = () => mocks.follow()
  return render(workbenchOf("/a.md"))
}

const edit = (next: string) => act(async () => mocks.edit(next))
const preview = () => screen.getByTestId("preview")

beforeEach(() => { mocks.write.mockReset() })
afterEach(cleanup)

it("sends a preview edit with the text it was made from and shows what was stored", async () => {
  openWorkbench()
  const write = heldWrite()
  await edit("text, edited")
  expect(mocks.write.mock.calls).toEqual([["/a.md", "text, edited", "text"]])
  await write.store("agent\ntext, edited")
  expect(preview()).toHaveTextContent("agent text, edited")
})

it("keeps edits made before the first is answered, one write at a time", async () => {
  openWorkbench()
  const [first, second, third] = [heldWrite(), heldWrite(), heldWrite()]
  await act(async () => { mocks.edit("one"); mocks.edit("one two") })
  expect(mocks.write.mock.calls).toEqual([["/a.md", "one", "text"]])

  // The echo of the first write must not take the second edit away from the third
  await first.store("one")
  act(() => mocks.follow())
  expect(preview()).toHaveTextContent("one two")
  await edit("one two three")
  await second.store("one two")
  await third.store("one two three")
  expect(mocks.write.mock.calls.slice(1)).toEqual([["/a.md", "one two", "one"], ["/a.md", "one two three", "one two"]])
  expect(preview()).toHaveTextContent("one two three")
})

it("goes on from the stored text while the workbench cannot follow the file, then shows the file's text again", async () => {
  openWorkbench()
  mocks.refresh = () => {}
  const write = heldWrite()
  await edit("one")
  await write.store("agent\none")
  expect(preview()).toHaveTextContent("agent one")

  heldWrite()
  await edit("agent\none two")
  expect(mocks.write).toHaveBeenLastCalledWith("/a.md", "agent\none two", "agent\none")
})

it("shows the text from before the edit when the file comes back to it", async () => {
  openWorkbench()
  const write = heldWrite()
  await edit("one")
  await write.store("one")
  act(() => { mocks.disk = "text"; mocks.follow() })
  expect(preview()).toHaveTextContent("text")
})

it("sends an edit made on top of a failed one over the text both were made from", async () => {
  openWorkbench()
  const [first, second] = [heldWrite(), heldWrite()]
  await act(async () => { mocks.edit("first"); mocks.edit("first second") })
  await first.refuse(new Error("disk full"))
  expect(screen.getByRole("status")).toHaveTextContent("disk full")
  expect(mocks.write).toHaveBeenLastCalledWith("/a.md", "first second", "text")
  await second.store("first second")
  expect(screen.getByRole("status")).toBeEmptyDOMElement()
})

it("shows and edits another file's own text while an edit of the previous file is unanswered", async () => {
  const { rerender } = openWorkbench()
  heldWrite()
  await edit("text, edited")

  rerender(workbenchOf("/b.md"))
  act(() => { mocks.disk = "other"; mocks.follow() })
  expect(preview()).toHaveTextContent("other")

  heldWrite()
  await edit("other, edited")
  expect(mocks.write).toHaveBeenLastCalledWith("/b.md", "other, edited", "other")
})

it("says that an edit was refused and goes back to what the file holds", async () => {
  openWorkbench()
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
