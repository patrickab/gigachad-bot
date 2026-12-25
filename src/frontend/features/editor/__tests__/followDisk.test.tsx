// Editors following their file: changes on disk reach the text, Neovim, the file panel and the rendered preview.
// - What the user typed or drew stays through them, and a file that could not be read is never written
// - The watch socket is faked, the follow code behind it is real; every test closes its editors so the next starts without a socket
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { FilePanelProvider, FilePanelSlot, useOpenFile } from "../FilePanel"
import { ArchitectureSourceEditor, TextDocumentEditor } from "../TextDocumentEditor"
import { KeyScope } from "@/contexts/KeyScope"
import { DocumentEditor } from "../DocumentEditor"
import { architectureResource, type ChangeEvent } from "@/lib/client"
import type { CanvasDocument } from "@/lib/domain/canvasDocument"

const api = vi.hoisted(() => ({
  loadFileViewerText: vi.fn<(path: string) => Promise<string>>(),
  readFileRootRendered: vi.fn<(path: string) => Promise<string>>(),
  writeRootFile: vi.fn(),
  writeDocument: vi.fn(),
  writeArchitectureSource: vi.fn(),
  ApiError: class ApiError extends Error {
    constructor(message = "", public status = 500) { super(message) }
  },
}))
vi.mock("@/lib/client/api", () => api)
const changeFeed = vi.hoisted(() => ({ listeners: new Set<(event: ChangeEvent) => void>() }))
vi.mock("@/lib/client/streams/changes", () => ({
  syncCursorReady: () => Promise.resolve(),
  subscribeToChanges: (listener: (event: ChangeEvent) => void) => {
    changeFeed.listeners.add(listener)
    return () => changeFeed.listeners.delete(listener)
  },
}))

// The follow primitive is real, from the watch socket's `changed` frame to the editor: only the WebSocket is faked.
vi.mock("@/lib/client/urls", () => ({ fileWatchUrl: () => "ws://backend/files/watch" }))

class FakeSocket {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static readonly CLOSED = 3
  static instances: FakeSocket[] = []
  readyState = FakeSocket.CONNECTING
  sent: string[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onclose: (() => void) | null = null

  constructor(readonly url: string) { FakeSocket.instances.push(this) }

  send(data: string) { this.sent.push(data) }

  close() {
    this.readyState = FakeSocket.CLOSED
    this.onclose?.()
  }

  open() {
    this.readyState = FakeSocket.OPEN
    this.onopen?.()
  }

  get watched(): { files: string[]; folders: string[] } | undefined {
    const last = this.sent.at(-1)
    return last ? JSON.parse(last) : undefined
  }
}

const neovim = vi.hoisted(() => ({ enabled: false, setContent: vi.fn(), send: (_command: { type: string; content?: string; path?: string }): boolean => false, save: async (_text: string, _path: string, _base: string): Promise<unknown> => undefined }))
neovim.send = (command) => command.type === "set_content" && neovim.setContent(command.content, command.path)
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: true, enabled: neovim.enabled, setPreferred: () => {} }) }))
vi.mock("../NeovimEditor", () => ({
  NeovimEditor: () => <div>neovim</div>,
  useNeovimTerminal: (_document: unknown, save: (text: string, path: string, base: string) => Promise<unknown>) => {
    neovim.save = save
    return { unsaved: new Map(), saveUnsaved: async () => {}, terminal: null, status: { state: "running" }, restart: () => {}, send: neovim.send }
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
vi.mock("@/components/content/LaTeXMarkdown", () => ({
  LaTeXMarkdown: ({ content, onContentChange }: { content: string; onContentChange?: (next: string) => void }) => {
    preview.edit = onContentChange
    return <output data-testid="rendered-markdown">{content}</output>
  },
}))
const preview = vi.hoisted(() => ({ edit: undefined as ((next: string) => void) | undefined }))
// The drawing surface has its own tests; here a click stands for a drawn page
vi.mock("../canvas/CanvasEditor", () => ({
  CanvasEditor: ({ doc, onChange }: { doc: CanvasDocument; onChange: (next: CanvasDocument) => void }) => (
    <button onClick={() => onChange({ ...doc, frames: [...doc.frames, { id: "drawn", kind: "page", x: 0, y: 0, width: 794 }] })}>draw on {doc.frames.length} pages</button>
  ),
}))
vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })

const PATH = "/repo/notes.md"

/** The editor registered its file with the watch socket. Another writer then changes `path` on disk to `text` and the server reports it. */
async function changeOnDisk(path: string, text: string) {
  const socket = await waitFor(() => {
    const open = FakeSocket.instances.at(-1)
    expect(open).toBeDefined()
    expect(open!.readyState).not.toBe(FakeSocket.CLOSED)
    return open!
  })
  if (socket.readyState === FakeSocket.CONNECTING) socket.open()
  await waitFor(() => expect(socket.watched?.files).toContain(path))
  api.loadFileViewerText.mockResolvedValue(text)
  await act(async () => { socket.onmessage?.({ data: JSON.stringify({ type: "changed", path }) }) })
}

/** Another device changed the stored document `key`. */
async function changeStored(key: string) {
  await act(async () => { changeFeed.listeners.forEach((listener) => listener({ resource_kind: "document", resource_key: key } as ChangeEvent)) })
}

const showPreview = async () => fireEvent.click(await screen.findByRole("button", { name: "Preview" }))
const documentText = () => screen.findByRole("textbox", { name: "Document text" })
const type = (textbox: HTMLElement, value: string) => fireEvent.change(textbox, { target: { value } })
const pressSave = () => fireEvent.keyDown(document, { key: "s", ctrlKey: true })

function OpenButton() {
  const openFile = useOpenFile()
  return <button onClick={() => openFile(PATH)}>open file</button>
}

async function openFilePanel() {
  render(<FilePanelProvider><OpenButton /><FilePanelSlot /></FilePanelProvider>)
  fireEvent.click(screen.getByRole("button", { name: "open file" }))
}

beforeEach(() => {
  vi.stubGlobal("WebSocket", FakeSocket)
  neovim.enabled = false
  neovim.setContent.mockReset()
  api.writeRootFile.mockReset().mockResolvedValue(undefined)
  api.writeDocument.mockReset().mockResolvedValue(undefined)
  api.writeArchitectureSource.mockReset()
  api.loadFileViewerText.mockReset().mockResolvedValue("one")
  api.readFileRootRendered.mockReset().mockReturnValue(new Promise(() => {}))
})
afterEach(async () => {
  cleanup()
  // Leaving the last editor closes the shared watch socket after its debounce, the next test starts without it
  await waitFor(() => expect(FakeSocket.instances.every((socket) => socket.readyState === FakeSocket.CLOSED)).toBe(true))
  FakeSocket.instances = []
})

it("a followed change reaches a clean plain editor", async () => {
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  expect(await screen.findByRole("textbox", { name: "Document text" })).toHaveValue("one")

  await changeOnDisk(PATH, "two")
  expect(screen.getByRole("textbox", { name: "Document text" })).toHaveValue("two")
})

it("a dirty plain editor keeps its text, and follows again once saved", async () => {
  api.writeRootFile.mockResolvedValue(undefined)
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  const textbox = await screen.findByRole("textbox", { name: "Document text" })
  fireEvent.change(textbox, { target: { value: "mine" } })

  await changeOnDisk(PATH, "theirs")
  expect(textbox).toHaveValue("mine")

  // Ctrl+S in a canvas window over the editor is not its save
  render(<KeyScope><button>drawing</button></KeyScope>)
  fireEvent.keyDown(screen.getByRole("button", { name: "drawing" }), { key: "s", ctrlKey: true })
  expect(api.writeRootFile).not.toHaveBeenCalled()
  fireEvent.keyDown(document, { key: "s", ctrlKey: true })
  await waitFor(() => expect(api.writeRootFile).toHaveBeenCalledWith(PATH, "mine", "one"))
  await changeOnDisk(PATH, "theirs again")
  expect(textbox).toHaveValue("theirs again")
})

it.each([
  ["new text", "mine and more"],
  ["the text from before the save", "one"],
])("%s typed while a save runs survives the next outside change", async (_case, typed) => {
  const write = Promise.withResolvers<void>()
  api.writeRootFile.mockReturnValueOnce(write.promise)
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  const textbox = await documentText()
  type(textbox, "mine")
  pressSave()
  await waitFor(() => expect(api.writeRootFile).toHaveBeenCalledWith(PATH, "mine", "one"))

  type(textbox, typed)
  await act(async () => { write.resolve() })
  await changeOnDisk(PATH, "theirs")
  expect(textbox).toHaveValue(typed)
})

it("an edited text whose file changed on disk is saved over the text it was made from, and the merged text is shown", async () => {
  api.writeRootFile.mockResolvedValueOnce("theirs\nmine")
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  const textbox = await documentText()
  type(textbox, "one\nmine")
  await changeOnDisk(PATH, "theirs")

  pressSave()
  await waitFor(() => expect(textbox).toHaveValue("theirs\nmine"))
  expect(api.writeRootFile).toHaveBeenLastCalledWith(PATH, "one\nmine", "one")

  type(textbox, "theirs\nmine again")
  pressSave()
  await waitFor(() => expect(api.writeRootFile).toHaveBeenLastCalledWith(PATH, "theirs\nmine again", "theirs\nmine"))
})

it("text typed while a merged save runs stays, and is saved over the text it was made from", async () => {
  const write = Promise.withResolvers<string>()
  api.writeRootFile.mockReturnValueOnce(write.promise)
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  const textbox = await documentText()
  type(textbox, "one\nmine")
  pressSave()
  await waitFor(() => expect(api.writeRootFile).toHaveBeenCalledTimes(1))
  type(textbox, "one\nmine and more")
  await act(async () => { write.resolve("theirs\nmine") })
  expect(textbox).toHaveValue("one\nmine and more")

  api.writeRootFile.mockResolvedValueOnce("theirs\nmine and more")
  pressSave()
  await waitFor(() => expect(textbox).toHaveValue("theirs\nmine and more"))
  expect(api.writeRootFile).toHaveBeenLastCalledWith(PATH, "one\nmine and more", "one\nmine")
})

it("a save refused over a file changed on disk keeps the text and says so, a further save replaces the file", async () => {
  api.writeRootFile.mockRejectedValueOnce(new api.ApiError("The file changed on disk", 409))
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  const textbox = await documentText()
  type(textbox, "mine")
  await changeOnDisk(PATH, "theirs")
  pressSave()
  expect(await screen.findByRole("alert")).toHaveTextContent("The file changed on disk")
  expect(textbox).toHaveValue("mine")

  pressSave()
  // Over the text that refused it, which the backend then replaces
  await waitFor(() => expect(api.writeRootFile).toHaveBeenLastCalledWith(PATH, "mine", "theirs"))
  await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument())
  expect(textbox).toHaveValue("mine")
})

it("Neovim's text is saved over the base Neovim names, for a mounted file and a stored document", async () => {
  neovim.enabled = true
  api.writeRootFile.mockResolvedValueOnce("merged file")
  api.writeDocument.mockResolvedValueOnce({ content: "merged document" })
  const file = render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  await screen.findByText("neovim")
  await act(async () => expect(await neovim.save("typed", PATH, "older")).toBe("merged file"))
  expect(api.writeRootFile).toHaveBeenLastCalledWith(PATH, "typed", "older")
  file.unmount()

  render(<TextDocumentEditor path="project/thesis/document/notes.md" slug="thesis" onClose={vi.fn()} />)
  await screen.findByText("neovim")
  await act(async () => expect(await neovim.save("typed", "notes.md", "older")).toBe("merged document"))
  expect(api.writeDocument).toHaveBeenLastCalledWith("thesis", "notes.md", "typed", "older")
})

it("a preview edit beside Neovim is saved over the text it was made from, and Neovim takes the merged text", async () => {
  neovim.enabled = true
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  await showPreview()
  api.writeRootFile.mockResolvedValueOnce("theirs\nmine")
  api.loadFileViewerText.mockResolvedValue("theirs\nmine")
  await act(async () => preview.edit?.("one\nmine"))
  expect(api.writeRootFile).toHaveBeenLastCalledWith(PATH, "one\nmine", "one")
  await waitFor(() => expect(neovim.setContent).toHaveBeenLastCalledWith("theirs\nmine", PATH))
  expect(screen.getByTestId("rendered-markdown").textContent).toBe("theirs\nmine")
})

it("a refused preview edit beside Neovim says so and never reaches Neovim's buffer", async () => {
  neovim.enabled = true
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  await showPreview()
  api.writeRootFile.mockRejectedValueOnce(new api.ApiError("The file changed on disk", 409))
  api.loadFileViewerText.mockResolvedValue("theirs")
  await act(async () => preview.edit?.("mine"))
  expect(await screen.findByRole("alert")).toHaveTextContent(/edit was not saved/)
  await waitFor(() => expect(screen.getByTestId("rendered-markdown")).toHaveTextContent("theirs"))
  expect(neovim.setContent).not.toHaveBeenCalledWith("mine", PATH)
})

it.each([
  ["arrives", (read: PromiseWithResolvers<string>) => read.resolve("theirs")],
  ["fails", (read: PromiseWithResolvers<string>) => read.reject(new api.ApiError())],
])("text typed while a stored document is read again stays when that read %s", async (_case, finish) => {
  const key = "project/proj/document/notes.md"
  render(<TextDocumentEditor path={key} slug="proj" onClose={vi.fn()} />)
  const textbox = await documentText()
  const read = Promise.withResolvers<string>()
  api.loadFileViewerText.mockReturnValueOnce(read.promise)
  await changeStored(key)
  await waitFor(() => expect(api.loadFileViewerText).toHaveBeenCalledTimes(2))

  type(textbox, "mine")
  await act(async () => { finish(read) })
  expect(await documentText()).toHaveValue("mine")
})

it("a clean stored document shows what another device saved", async () => {
  const key = "project/proj/document/notes.md"
  render(<TextDocumentEditor path={key} slug="proj" onClose={vi.fn()} />)
  const textbox = await documentText()
  api.loadFileViewerText.mockResolvedValue("theirs")
  await changeStored(key)
  await waitFor(() => expect(textbox).toHaveValue("theirs"))
})

it.each([
  ["replaces the saved text", null, "stored"],
  ["leaves text typed meanwhile", "typed later", "typed later"],
])("the read-back after an architecture save %s", async (_case, typedMeanwhile, shown) => {
  api.writeArchitectureSource.mockResolvedValue({ created: [], model: { errors: [], kinds: [], elements: [], views: [], tree: [] } })
  render(<ArchitectureSourceEditor path="graph/proj/backend.c4" slug="proj" onClose={vi.fn()} />)
  const textbox = await documentText()
  const readBack = Promise.withResolvers<string>()
  api.loadFileViewerText.mockReturnValueOnce(readBack.promise)
  type(textbox, "saved")
  pressSave()
  await waitFor(() => expect(api.loadFileViewerText).toHaveBeenCalledTimes(2))

  if (typedMeanwhile !== null) type(textbox, typedMeanwhile)
  await act(async () => { readBack.resolve("stored") })
  expect(textbox).toHaveValue(shown)
})

it.each([
  ["text", PATH, 500],
  ["text", PATH, 403],
  ["canvas", "/repo/board.canvas", 500],
  ["canvas", "/repo/board.canvas", 403],
])("a %s file (%s) whose load fails with %i is not written by saving or closing", async (_kind, path, status) => {
  api.loadFileViewerText.mockRejectedValue(new api.ApiError("", status))
  const { unmount } = render(<DocumentEditor path={path} slug="" onClose={vi.fn()} />)
  expect(await screen.findByRole("alert")).toHaveTextContent("left untouched")
  await act(async () => { pressSave() })
  unmount()
  await act(async () => {})
  expect(api.writeRootFile).not.toHaveBeenCalled()
})

it("the text of one file is not saved into the next one, whose load failed", async () => {
  const { rerender } = render(<DocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  await documentText()
  api.loadFileViewerText.mockRejectedValue(new api.ApiError())
  rerender(<DocumentEditor path="/repo/other.md" slug="" onClose={vi.fn()} />)
  await screen.findByRole("alert")
  await act(async () => { pressSave() })
  expect(api.writeRootFile).not.toHaveBeenCalled()
})

it("a drawing not saved yet goes to its own canvas when another one opens", async () => {
  api.loadFileViewerText.mockResolvedValue("")
  const { rerender } = render(<DocumentEditor path="/repo/first.canvas" slug="" onClose={vi.fn()} />)
  fireEvent.click(await screen.findByText("draw on 0 pages"))
  rerender(<DocumentEditor path="/repo/second.canvas" slug="" onClose={vi.fn()} />)
  await screen.findByText("draw on 0 pages")
  pressSave()
  await waitFor(() => expect(api.writeRootFile).toHaveBeenCalledTimes(2))
  expect(api.writeRootFile).toHaveBeenCalledWith("/repo/first.canvas", expect.stringContaining("drawn"), "")
  expect(api.writeRootFile).toHaveBeenCalledWith("/repo/second.canvas", expect.not.stringContaining("drawn"), "")
})

it("a canvas that becomes unreadable on disk is refused, not overwritten, and shown again once repaired", async () => {
  const path = "/repo/board.canvas"
  const readable = JSON.stringify({ version: 1, frames: [] })
  api.loadFileViewerText.mockResolvedValue(readable)
  render(<DocumentEditor path={path} slug="" onClose={vi.fn()} />)
  await screen.findByText("draw on 0 pages")

  await changeOnDisk(path, JSON.stringify({ version: 2 }))
  expect(await screen.findByRole("alert")).toHaveTextContent("left untouched")
  await act(async () => { pressSave() })
  expect(api.writeRootFile).not.toHaveBeenCalled()

  await changeOnDisk(path, readable)
  expect(await screen.findByText("draw on 0 pages")).toBeInTheDocument()
})

it("a Neovim document gets the followed text through setContent", async () => {
  neovim.enabled = true
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  await waitFor(() => expect(screen.getByText("neovim")).toBeInTheDocument())

  await changeOnDisk(PATH, "two")
  expect(neovim.setContent).toHaveBeenCalledWith("two", PATH)
})

it("a render that changes nothing hands the memoized preview the same edit callback beside Neovim", async () => {
  neovim.enabled = true
  const editor = <TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />
  const { rerender } = render(editor)
  await showPreview()
  const editBefore = preview.edit
  expect(editBefore).toBeDefined()

  rerender(<TextDocumentEditor {...editor.props} onClose={vi.fn()} />)
  expect(preview.edit).toBe(editBefore)
})

it("a Neovim document is not pushed the text it already has", async () => {
  neovim.enabled = true
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  await waitFor(() => expect(screen.getByText("neovim")).toBeInTheDocument())

  await changeOnDisk(PATH, "one")
  expect(neovim.setContent).not.toHaveBeenCalled()
})

it("a followed change reaches the file panel's text view", async () => {
  await openFilePanel()
  expect(await screen.findByTestId("rendered-markdown")).toHaveTextContent("one")

  await changeOnDisk(PATH, "two")
  expect(screen.getByTestId("rendered-markdown")).toHaveTextContent("two")
})

it("the file panel's Neovim gets the followed text through setContent", async () => {
  neovim.enabled = true
  await openFilePanel()
  await waitFor(() => expect(screen.getByText("neovim")).toBeInTheDocument())

  await changeOnDisk(PATH, "two")
  expect(neovim.setContent).toHaveBeenCalledWith("two", PATH)
})

it("a shell script holding [[ never asks for a rendered copy", async () => {
  const script = "if [[ -f x ]]; then echo yes; fi"
  api.loadFileViewerText.mockResolvedValue(script)
  render(<TextDocumentEditor path="/repo/run.sh" slug="" onClose={vi.fn()} />)
  await screen.findByRole("textbox", { name: "Document text" })
  expect(api.readFileRootRendered).not.toHaveBeenCalled()

  fireEvent.click(screen.getByRole("button", { name: "Preview" }))
  expect(screen.getByTestId("rendered-markdown")).toHaveTextContent(script)
  expect(api.readFileRootRendered).not.toHaveBeenCalled()
})

it("a Markdown preview asks once for its rendered copy and keeps it until the changed file's copy arrives", async () => {
  api.loadFileViewerText.mockResolvedValue("![[a.png]] one")
  api.readFileRootRendered.mockResolvedValueOnce("resolved one")
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  await screen.findByRole("textbox", { name: "Document text" })
  expect(api.readFileRootRendered).not.toHaveBeenCalled()

  fireEvent.click(screen.getByRole("button", { name: "Preview" }))
  await waitFor(() => expect(screen.getByTestId("rendered-markdown")).toHaveTextContent("resolved one"))
  expect(api.readFileRootRendered).toHaveBeenCalledTimes(1)

  const nextCopy = Promise.withResolvers<string>()
  api.readFileRootRendered.mockReturnValueOnce(nextCopy.promise)
  await changeOnDisk(PATH, "![[a.png]] two")
  expect(api.readFileRootRendered).toHaveBeenCalledTimes(2)
  expect(screen.getByTestId("rendered-markdown")).toHaveTextContent("resolved one")

  await act(async () => { nextCopy.resolve("resolved two") })
  expect(screen.getByTestId("rendered-markdown")).toHaveTextContent("resolved two")
})

it("a Markdown preview shows the saved text", async () => {
  api.writeRootFile.mockResolvedValue(undefined)
  api.loadFileViewerText.mockResolvedValue("[[note]] one")
  api.readFileRootRendered.mockResolvedValueOnce("resolved one").mockResolvedValueOnce("resolved two")
  render(<TextDocumentEditor path={PATH} slug="" onClose={vi.fn()} />)
  fireEvent.change(await screen.findByRole("textbox", { name: "Document text" }), { target: { value: "[[note]] two" } })
  fireEvent.click(screen.getByRole("button", { name: "Preview" }))
  await waitFor(() => expect(screen.getByTestId("rendered-markdown")).toHaveTextContent("resolved one"))

  fireEvent.keyDown(document, { key: "s", ctrlKey: true })
  await waitFor(() => expect(screen.getByTestId("rendered-markdown")).toHaveTextContent("resolved two"))
})

it("a .c4 saved from the document editor updates every open window of its project", async () => {
  const saved = { created: [], model: { errors: [], kinds: [], elements: [], views: [], tree: [] } }
  api.writeArchitectureSource.mockResolvedValue(saved)
  render(<ArchitectureSourceEditor path="graph/proj/backend.c4" slug="proj" onClose={vi.fn()} />)
  fireEvent.change(await screen.findByRole("textbox", { name: "Document text" }), { target: { value: "model {}" } })
  fireEvent.keyDown(document, { key: "s", ctrlKey: true })
  await waitFor(() => expect(architectureResource("proj").get()).toBe(saved))
})
