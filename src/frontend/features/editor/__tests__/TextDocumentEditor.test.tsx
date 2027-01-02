// Closing and renaming an open document: Escape saves first, and a rename keeps the editor with its text and Neovim session.
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { compile } from "tailwindcss"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { DocumentEditor } from "../DocumentEditor"
import { saveProjectDocuments } from "../openDocuments"
import { announceFileMove, ApiError } from "@/lib/client"
import type { CanvasDocument } from "@/lib/domain/canvasDocument"
import { readUnsavedEdit } from "@/lib/storage"
import { FakeSocket, stubFakeSocket } from "@/__tests__/fakeSocket"

const api = vi.hoisted(() => ({
  loadFileViewerText: vi.fn<(path: string) => Promise<string>>(),
  writeRootFile: vi.fn<(path: string, text: string, base?: string) => Promise<string | undefined>>(),
  writeArchitectureSource: vi.fn(),
  writeDocument: vi.fn(),
}))
vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
vi.mock("@/lib/client/streams/changes", () => ({ syncCursorReady: () => Promise.resolve(), subscribeToChanges: () => () => {} }))
vi.mock("@/lib/client/urls", () => ({ fileWatchUrl: () => "ws://backend/files/watch" }))

const neovim = vi.hoisted(() => ({
  enabled: false,
  sessionKeys: new Set<string>(),
  save: vi.fn<(text: string, path: string, base: string) => Promise<unknown>>(),
  saveUnsaved: vi.fn<(path: string) => Promise<void>>(),
}))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: true, enabled: neovim.enabled, setPreferred: () => {} }) }))
vi.mock("../NeovimEditor", () => ({
  NeovimEditor: () => <div>neovim</div>,
  useNeovimTerminal: (document: { key: string } | null, save: typeof neovim.save) => {
    neovim.save = save
    if (document) neovim.sessionKeys.add(document.key)
    return { unsaved: new Map(), saveUnsaved: neovim.saveUnsaved, terminal: null, status: { state: "running" }, restart: () => {}, send: () => true }
  },
}))
vi.mock("../AssistedConsoleEditor", () => ({
  AssistedConsoleEditor: ({ value, onChange, children }: { value: string; onChange: (value: string) => void; children: ReactNode }) => (
    <>
      <textarea aria-label="Document text" value={value} onChange={(event) => onChange(event.target.value)} />
      {children}
    </>
  ),
}))
// The drawing surface has its own tests; here a click stands for a drawn page
vi.mock("../canvas/CanvasEditor", () => ({
  CanvasEditor: ({ doc, onChange }: { doc: CanvasDocument; onChange: (next: CanvasDocument) => void }) => (
    <button onClick={() => onChange({ ...doc, frames: [...doc.frames, { id: "drawn", kind: "page", x: 0, y: 0, width: 794 }] })}>draw on {doc.frames.length} pages</button>
  ),
}))

const PATH = "/repo/notes.md"
const RENAMED = "/repo/renamed.md"

const documentText = () => screen.findByRole("textbox", { name: "Document text" })
const type = async (value: string) => fireEvent.change(await documentText(), { target: { value } })
const pressSave = () => act(async () => { fireEvent.keyDown(document, { key: "s", ctrlKey: true }) })
const pressEscape = () => act(async () => { fireEvent.keyDown(document.body, { key: "Escape" }) })

/** An open document, and how its tab follows a rename or opens another file. */
function openDocument(path: string) {
  const onClose = vi.fn()
  const editor = (shown: string) => <DocumentEditor path={shown} slug="" onClose={onClose} />
  const { rerender, unmount } = render(editor(path))
  const show = (shown: string) => rerender(editor(shown))
  const rename = (to: string) => act(async () => {
    announceFileMove({ from: path, to })
    show(to)
  })
  return { onClose, show, rename, unmount }
}

beforeEach(() => {
  stubFakeSocket()
  localStorage.clear()
  neovim.enabled = false
  neovim.sessionKeys.clear()
  neovim.saveUnsaved.mockReset().mockResolvedValue()
  api.writeRootFile.mockReset().mockResolvedValue(undefined)
  api.writeArchitectureSource.mockReset()
  api.writeDocument.mockReset().mockResolvedValue({ content: "mine" })
  api.loadFileViewerText.mockReset().mockResolvedValue("one")
})
afterEach(async () => {
  cleanup()
  // Leaving the last editor closes the shared watch socket after its debounce, the next test starts without it
  await waitFor(() => expect(FakeSocket.instances.every((socket) => socket.readyState === FakeSocket.CLOSED)).toBe(true))
})

it.each([
  ["a text's Edit/Preview switch", PATH, (group: HTMLElement) => group],
  ["an artifact's Render/Text switch", "/repo/chart.plot.json", (group: HTMLElement) => group.parentElement!],
])("on a touch screen %s covers no text", async (_kind, path, positionedBox) => {
  openDocument(path)
  const box = positionedBox(await screen.findByRole("group", { name: "Show as" }))

  // jsdom has no media queries, so the rule is read from the CSS of the box's classes
  const css = (await compile("@tailwind utilities;")).build([...box.classList])

  expect(css).toMatch(/@media\s*\(hover:\s*none\)\s*\{[^{}]*\{\s*position: static;/)
})

it("a project rename saves the unsaved text of the project's stored documents first", async () => {
  openDocument("project/proj/document/notes.md")
  await type("mine")
  expect(saveProjectDocuments("other")).toBeNull()

  await act(async () => { expect(await saveProjectDocuments("proj")).toBe(true) })
  expect(api.writeDocument).toHaveBeenCalledExactlyOnceWith("proj", "notes.md", "mine", "one")
})

it("a document opened from another project is saved in its own", async () => {
  render(<DocumentEditor path="project/first/document/data.csv" slug="second" onClose={vi.fn()} />)
  await type("mine")
  await pressSave()
  expect(api.writeDocument).toHaveBeenCalledExactlyOnceWith("first", "data.csv", "mine", "one")
})

it("Escape closes only once the text is saved", async () => {
  const write = Promise.withResolvers<undefined>()
  api.writeRootFile.mockReturnValue(write.promise)
  const { onClose } = openDocument(PATH)
  await type("mine")
  await pressEscape()
  expect(api.writeRootFile).toHaveBeenCalledExactlyOnceWith(PATH, "mine", "one")
  expect(onClose).not.toHaveBeenCalled()
  await act(async () => write.resolve(undefined))
  expect(onClose).toHaveBeenCalledOnce()
})

it("Escape closes an unchanged document without writing it", async () => {
  const { onClose } = openDocument(PATH)
  await documentText()
  await pressEscape()
  expect(onClose).toHaveBeenCalledOnce()
  expect(api.writeRootFile).not.toHaveBeenCalled()
})

it.each([
  ["a text", PATH, api.writeRootFile],
  ["an architecture source", "graph/proj/backend.c4", api.writeArchitectureSource],
])("a refused save on Escape keeps %s open with its text and the reason", async (_kind, path, write) => {
  write.mockRejectedValue(new ApiError("Disk is full", 507))
  const { onClose } = openDocument(path)
  await type("mine")
  await pressEscape()
  expect(onClose).not.toHaveBeenCalled()
  expect(screen.getByRole("alert")).toHaveTextContent("Disk is full")
  expect(await documentText()).toHaveValue("mine")
})

it("a refused leave of a gone file tells how to go on", async () => {
  api.writeRootFile.mockImplementation(async (_path, _text, base) => {
    if (base !== "") throw new ApiError("The file was deleted.", 409, "file_gone")
    return undefined
  })
  const { onClose } = openDocument(PATH)
  await type("mine")
  await pressEscape()
  expect(onClose).not.toHaveBeenCalled()
  expect(screen.getByRole("alert")).toHaveTextContent("Click into the text and press Ctrl+S twice to write it anew.")

  // What the notice promises
  await pressSave()
  await pressSave()
  expect(api.writeRootFile).toHaveBeenLastCalledWith(PATH, "mine", "")
  expect(screen.queryByRole("alert")).toBeNull()
})

it("text typed while Escape saves keeps the document open", async () => {
  const write = Promise.withResolvers<undefined>()
  api.writeRootFile.mockReturnValue(write.promise)
  const { onClose } = openDocument(PATH)
  await type("mine")
  await pressEscape()
  await type("mine and more")
  await act(async () => write.resolve(undefined))
  expect(onClose).not.toHaveBeenCalled()
  expect(await documentText()).toHaveValue("mine and more")
})

it("Escape keeps the document open while Neovim's text cannot be saved", async () => {
  neovim.enabled = true
  neovim.saveUnsaved.mockRejectedValue(new Error("Disk is full"))
  const { onClose } = openDocument(PATH)
  await screen.findByText("neovim")
  await pressEscape()
  expect(onClose).not.toHaveBeenCalled()
  expect(screen.getByRole("alert")).toHaveTextContent("Disk is full")
})

it("a rename keeps unsaved text, and the next save goes to the new path", async () => {
  const { rename } = openDocument(PATH)
  await type("mine")
  const textbox = await documentText()
  await rename(RENAMED)
  expect(await documentText()).toBe(textbox)
  expect(textbox).toHaveValue("mine")
  await pressSave()
  expect(api.writeRootFile).toHaveBeenCalledExactlyOnceWith(RENAMED, "mine", "one")
})

it("a rename keeps the Neovim session, whose saves go to the new path", async () => {
  neovim.enabled = true
  const { rename } = openDocument(PATH)
  await screen.findByText("neovim")
  await rename(RENAMED)
  expect([...neovim.sessionKeys]).toEqual([PATH])
  await act(async () => { await neovim.save("typed", RENAMED, "one") })
  expect(api.writeRootFile).toHaveBeenCalledExactlyOnceWith(RENAMED, "typed", "one")
})

it("another file under a name the document once had gets a fresh editor", async () => {
  const { rename, show } = openDocument(PATH)
  await rename(RENAMED)
  await type("mine")
  api.loadFileViewerText.mockResolvedValue("another")
  show(PATH)
  await waitFor(async () => expect(await documentText()).toHaveValue("another"))
  await type("another, edited")
  show(RENAMED)
  await waitFor(async () => expect(await documentText()).toHaveValue("another"))
})

it("a renamed canvas on disk saves its drawing only to the new path", async () => {
  api.loadFileViewerText.mockResolvedValue("")
  const { rename, unmount } = openDocument("/repo/first.canvas")
  fireEvent.click(await screen.findByText("draw on 0 pages"))
  await rename("/repo/second.canvas")
  expect(screen.getByText("draw on 1 pages")).toBeInTheDocument()
  unmount()
  await waitFor(() => expect(api.writeRootFile).toHaveBeenCalled())
  expect(api.writeRootFile.mock.calls.map(([path]) => path)).toEqual(["/repo/second.canvas"])
})

it("the kept copy of a drawing that could not be saved moves with its canvas", async () => {
  api.loadFileViewerText.mockResolvedValue("")
  api.writeRootFile.mockRejectedValue(new ApiError("Disk is full", 507))
  const { rename } = openDocument("/repo/first.canvas")
  fireEvent.click(await screen.findByText("draw on 0 pages"))
  await pressSave()
  await rename("/repo/second.canvas")
  expect(readUnsavedEdit("file-canvas", "/repo/first.canvas")).toBeNull()
  expect(readUnsavedEdit("file-canvas", "/repo/second.canvas")).toMatchObject({ base: "" })
})
