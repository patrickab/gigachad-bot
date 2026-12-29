// Failed actions on the real CanvasEditor: the reason they show, where, and when it goes away.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import type { CanvasDocument } from "@/lib/domain/canvasDocument"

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

import { CanvasCaptureContext } from "@/features/editor/canvas/LazyCanvas"
import { Harness, inkLayer, pasteImage, setUpPointerInput } from "./canvasHarness"

setUpPointerInput()
beforeEach(() => {
  vi.stubGlobal("ClipboardItem", class {})
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { write: api.writeClipboard } })
  api.renderPageToPng.mockResolvedValue(new Uint8Array([1]))
  api.writeClipboard.mockResolvedValue(undefined)
  api.renameDocument.mockResolvedValue({ ...NOTES, changed: [] })
  api.writeBinaryDocument.mockResolvedValue({ path: "project/proj/document/pasted.png" })
})
afterEach(() => {
  vi.resetAllMocks()
  Reflect.deleteProperty(navigator, "clipboard")
})

function renderCanvas({ attachments = [], onCapture = null }: { attachments?: CanvasDocument["attachments"]; onCapture?: ((png: File) => void) | null } = {}) {
  return render(
    <CanvasCaptureContext.Provider value={onCapture}>
      <Harness initialDoc={{ attachments }} slug="proj" />
    </CanvasCaptureContext.Provider>,
  ).container
}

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
    const rename = Promise.withResolvers()
    api.renameDocument.mockReturnValueOnce(rename.promise)
    renderCanvas()
    await openAddMenu()
    await renameInMenu("taken")
    fireEvent.click(screen.getByLabelText("Add to canvas"))

    await act(async () => { rename.reject(new Error(TAKEN)) })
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
    const firstWrite = Promise.withResolvers<{ path: string }>()
    api.writeBinaryDocument.mockReturnValueOnce(firstWrite.promise)
    api.writeBinaryDocument.mockRejectedValueOnce(new Error("Disk full"))
    renderCanvas()
    await pasteImage()
    await pasteImage()

    await act(async () => { firstWrite.resolve({ path: "project/proj/document/pasted.png" }) })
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
    const copy = Promise.withResolvers()
    api.writeClipboard.mockReturnValueOnce(copy.promise)
    const container = renderCanvas()
    await takeScreenshot(container)
    await takeScreenshot(container)

    await act(async () => { copy.reject(new Error("Write permission denied")) })
    expect(screen.queryByRole("alert")).toBeNull()
  })
})
