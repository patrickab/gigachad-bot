// Failed actions on the real CanvasEditor: the reason they show, where, and when it goes away.
import { useState } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { emptyCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"

const NOTES = { path: "project/proj/document/notes.md", name: "notes.md", mime: "text/markdown" }
const TAKEN = "A document with that name already exists there"

const api = vi.hoisted(() => ({
  renameDocument: vi.fn(),
  writeBinaryDocument: vi.fn(),
  renderPageToPng: vi.fn(),
  writeClipboard: vi.fn(),
}))
vi.mock("@/lib/client/api", () => ({
  canvasEndpoint: (key: string) => key,
  listProjectDocuments: async () => [NOTES],
  listNotes: async () => [],
  loadFileViewerText: async () => "",
  projectDocumentUrl: () => "",
  writeBinaryDocument: api.writeBinaryDocument,
}))
vi.mock("@/lib/client/api/documents", () => ({ renameDocument: api.renameDocument }))
vi.mock("@/lib/client/streams/changes", () => ({ syncCursorReady: () => Promise.resolve(), subscribeToChanges: () => () => {} }))
vi.mock("@/lib/canvasExport", () => ({ renderPageToPng: api.renderPageToPng }))
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: () => null }))

import { CanvasEditor } from "@/features/editor/canvas/CanvasEditor"
import { CanvasCaptureContext } from "@/features/editor/canvas/LazyCanvas"

const noop = () => {}
const activeTab: TabContextValue = {
  tab: { id: "t1", chatId: "c1", historyFile: null, title: null, config: DEFAULT_TAB_CONFIG, projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false },
  isActive: true,
  setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
}

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} })
  vi.stubGlobal("PointerEvent", class extends MouseEvent {
    pointerType = "mouse"
    pointerId = 1
  })
  vi.stubGlobal("ClipboardItem", class {})
  Element.prototype.setPointerCapture = noop
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { write: api.writeClipboard } })
  api.renderPageToPng.mockResolvedValue(new Uint8Array([1]))
  api.writeClipboard.mockResolvedValue(undefined)
  api.renameDocument.mockResolvedValue({ ...NOTES, changed: [] })
  api.writeBinaryDocument.mockResolvedValue({ path: "project/proj/document/pasted.png" })
})
afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetAllMocks()
  Reflect.deleteProperty(Element.prototype, "setPointerCapture")
  Reflect.deleteProperty(navigator, "clipboard")
})

function renderCanvas({ attachments = [], onCapture = null }: { attachments?: CanvasDocument["attachments"]; onCapture?: ((png: File) => void) | null } = {}) {
  function Harness() {
    const [doc, setDoc] = useState<CanvasDocument>({ ...emptyCanvasDoc(), attachments })
    return (
      <UndoDeleteProvider>
        <TabContext.Provider value={activeTab}>
          <CanvasCaptureContext.Provider value={onCapture}>
            <CanvasEditor doc={doc} onChange={setDoc} slug="proj" />
          </CanvasCaptureContext.Provider>
        </TabContext.Provider>
      </UndoDeleteProvider>
    )
  }
  return render(<Harness />).container
}

/** The drawing layer: the SVG in a box of its own, the dot grid lies directly on the canvas. */
const inkLayer = (container: HTMLElement) => container.querySelector('[tabindex="0"] > div > svg')!

async function openAddMenu() {
  await act(async () => { fireEvent.click(screen.getByLabelText("Add to canvas")) })
}

async function renameInMenu(name: string) {
  fireEvent.click(screen.getByLabelText("Rename notes.md"))
  const input = screen.getByLabelText("New name for notes.md")
  fireEvent.change(input, { target: { value: name } })
  await act(async () => { fireEvent.blur(input) })
}

async function takeScreenshot(container: HTMLElement) {
  fireEvent.click(screen.getByLabelText("Capture canvas"))
  const at = (x: number, y: number) => ({ clientX: x, clientY: y, button: 0, buttons: 1 })
  fireEvent.pointerDown(inkLayer(container), at(10, 10))
  fireEvent.pointerMove(inkLayer(container), at(200, 200))
  await act(async () => { fireEvent.pointerUp(inkLayer(container), at(200, 200)) })
}

async function pasteImage() {
  const item = { type: "image/png", getAsFile: () => new File(["fake"], "pasted.png", { type: "image/png" }) }
  await act(async () => { fireEvent.paste(window, { clipboardData: { items: [item] } }) })
}

describe("a refused rename", () => {
  it("shows its reason in the add menu and keeps the name, until a rename succeeds", async () => {
    api.renameDocument.mockRejectedValueOnce(new Error(TAKEN))
    renderCanvas()
    await openAddMenu()

    await renameInMenu("taken")
    expect(screen.getByRole("alert")).toHaveTextContent(TAKEN)
    expect(screen.getByLabelText("Add to canvas").parentElement).toContainElement(screen.getByRole("alert"))
    expect(screen.getByText("notes.md")).toBeInTheDocument()

    await renameInMenu("free")
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull())
  })

  it("is told on the canvas when the add menu closed meanwhile", async () => {
    let refuse: (cause: Error) => void = noop
    api.renameDocument.mockReturnValueOnce(new Promise((_, reject) => { refuse = reject }))
    renderCanvas()
    await openAddMenu()
    await renameInMenu("taken")
    fireEvent.click(screen.getByLabelText("Add to canvas"))

    await act(async () => { refuse(new Error(TAKEN)) })
    expect(screen.getByRole("alert")).toHaveTextContent(TAKEN)
  })

  it("shows its reason in the window whose title was edited, which keeps its name", async () => {
    api.renameDocument.mockRejectedValueOnce(new Error(TAKEN))
    const container = renderCanvas({ attachments: [{ id: "notes", kind: "document", path: NOTES.path, x: 0, y: 0, width: 720, height: 480 }] })
    fireEvent.doubleClick(screen.getByText("notes.md"))
    const input = container.querySelector("input")!
    fireEvent.change(input, { target: { value: "taken" } })
    await act(async () => { fireEvent.blur(input) })

    const attachmentWindow = within(container.querySelector<HTMLElement>(".canvas-card")!)
    expect(attachmentWindow.getByRole("alert")).toHaveTextContent(TAKEN)
    expect(attachmentWindow.getByText("notes.md")).toBeInTheDocument()

    fireEvent.click(screen.getByLabelText("Dismiss error"))
    expect(screen.queryByRole("alert")).toBeNull()
  })
})

describe("a pasted image that cannot be stored", () => {
  it("shows the reason until the next paste succeeds", async () => {
    api.writeBinaryDocument.mockRejectedValueOnce(new Error("Disk full"))
    renderCanvas()

    await pasteImage()
    expect(screen.getByRole("alert")).toHaveTextContent("Disk full")

    await pasteImage()
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("keeps its reason when an action begun before it failed succeeds", async () => {
    let store: (stored: { path: string }) => void = noop
    api.writeBinaryDocument.mockReturnValueOnce(new Promise((resolve) => { store = resolve }))
    api.writeBinaryDocument.mockRejectedValueOnce(new Error("Disk full"))
    renderCanvas()
    await pasteImage()
    await pasteImage()

    await act(async () => { store({ path: "project/proj/document/pasted.png" }) })
    expect(screen.getByRole("alert")).toHaveTextContent("Disk full")
  })

  it("steps aside while the user draws", async () => {
    api.writeBinaryDocument.mockRejectedValueOnce(new Error("Disk full"))
    const container = renderCanvas()
    await pasteImage()

    fireEvent.click(screen.getByLabelText("Pen"))
    fireEvent.pointerDown(inkLayer(container), { clientX: 10, clientY: 10, button: 0, buttons: 1 })
    expect(screen.getByText(/Disk full/).parentElement).toHaveClass("invisible")
    fireEvent.pointerUp(inkLayer(container), { clientX: 10, clientY: 10, button: 0 })
    expect(screen.getByText(/Disk full/).parentElement).not.toHaveClass("invisible")
  })
})

describe("a failed screenshot", () => {
  it("shows why it could not be rendered", async () => {
    api.renderPageToPng.mockRejectedValueOnce(new Error("Failed to create blob"))
    await takeScreenshot(renderCanvas())
    expect(screen.getByRole("alert")).toHaveTextContent("Could not take the screenshot: Failed to create blob")
  })

  it.each([
    ["reached the chat", vi.fn(), "Screenshot added to the chat, but not copied: Write permission denied"],
    ["had no chat to go to", null, "Screenshot not copied: Write permission denied"],
  ])("says that it was not copied when it %s", async (_, onCapture, message) => {
    api.writeClipboard.mockRejectedValueOnce(new Error("Write permission denied"))
    await takeScreenshot(renderCanvas({ onCapture }))
    expect(screen.getByRole("alert").textContent).toBe(message)
    if (onCapture) expect(onCapture).toHaveBeenCalledOnce()
  })

  it("stays silent once a later one was taken", async () => {
    let refuse: (cause: Error) => void = noop
    api.writeClipboard.mockReturnValueOnce(new Promise((_, reject) => { refuse = reject }))
    const container = renderCanvas()
    await takeScreenshot(container)
    await takeScreenshot(container)

    await act(async () => { refuse(new Error("Write permission denied")) })
    expect(screen.queryByRole("alert")).toBeNull()
  })
})
