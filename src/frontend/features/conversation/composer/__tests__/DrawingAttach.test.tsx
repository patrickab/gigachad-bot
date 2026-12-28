// A confirmed drawing that cannot be handed on: the dialog says why and keeps the drawing for another try.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { DrawingAttach, type DrawingMode } from "../DrawingAttach"

const { uploadFile, fetchBytes } = vi.hoisted(() => ({ uploadFile: vi.fn(), fetchBytes: vi.fn() }))
vi.mock("@/lib/client", async (importOriginal) => ({ ...(await importOriginal<typeof import("@/lib/client")>()), uploadFile, fetchBytes }))
// jsdom draws no canvas
vi.mock("@/lib/canvasExport", () => ({ renderStrokesToJpeg: async () => new Blob(["drawing"]) }))
vi.mock("@/contexts/SettingsContext", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/contexts/SettingsContext")>()), useSettings: () => ({ ocrModel: "model" }),
}))

const ATTACHMENT = { url: "/drawing.jpg" }

beforeEach(() => {
  uploadFile.mockReset().mockResolvedValue(ATTACHMENT)
  fetchBytes.mockReset()
  // jsdom has no pointer events: a mouse event carries the button and the position
  vi.stubGlobal("PointerEvent", MouseEvent)
  Element.prototype.setPointerCapture = () => {}
})

afterEach(() => { vi.unstubAllGlobals() })

/** The drawing surface: the dialog's one svg that is no icon. */
const surfaceOf = (dialog: HTMLElement) => dialog.querySelector("svg:not(.lucide)")!
const drawnStrokes = (dialog: HTMLElement) => surfaceOf(dialog).querySelectorAll("path").length

/** Opens the dialog in `mode`, draws one stroke and confirms it. */
async function confirmDrawing(mode: DrawingMode) {
  const onClose = vi.fn()
  const onAttach = vi.fn()
  render(<DrawingAttach mode={mode} chatId="chat" slug={null} onClose={onClose} onAttach={onAttach} onUpload={() => {}} />)
  const dialog = await screen.findByRole("dialog", { name: "Drawing" })
  const surface = surfaceOf(dialog)
  fireEvent.pointerDown(surface, { button: 0, clientX: 10, clientY: 10 })
  fireEvent.pointerMove(surface, { clientX: 60, clientY: 60 })
  fireEvent.pointerUp(surface)
  expect(drawnStrokes(dialog)).toBe(1)
  fireEvent.click(screen.getByRole("button", { name: "Confirm" }))
  return { dialog, onClose, onAttach }
}

it("shows why an upload failed, keeps the drawing and attaches it on the next try", async () => {
  uploadFile.mockRejectedValueOnce(new Error("disk full"))
  const { dialog, onClose, onAttach } = await confirmDrawing("attach")
  expect(await screen.findByRole("alert")).toHaveTextContent("disk full")
  expect(onClose).not.toHaveBeenCalled()
  expect(drawnStrokes(dialog)).toBe(1)

  fireEvent.click(screen.getByRole("button", { name: "Confirm" }))
  await waitFor(() => expect(onClose).toHaveBeenCalledOnce())
  expect(onAttach).toHaveBeenCalledExactlyOnceWith(ATTACHMENT)
  expect(screen.queryByRole("alert")).toBeNull()
})

it("keeps the drawing when its image cannot be loaded for the text recognition", async () => {
  fetchBytes.mockRejectedValue(new Error("connection lost"))
  const { dialog, onClose } = await confirmDrawing("ocr")
  expect(await screen.findByRole("alert")).toHaveTextContent("connection lost")
  expect(onClose).not.toHaveBeenCalled()
  expect(drawnStrokes(dialog)).toBe(1)
})
