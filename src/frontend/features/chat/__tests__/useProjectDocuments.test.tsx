// The document picker's choices: a canvas is attached as a picture, with a message on what it leaves out. A failed attach or
// add to the project is told with its cause, and the next success clears it.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { act, cleanup, renderHook } from "@testing-library/react"
import type { ChatInputHandle } from "@/features/conversation/composer/ChatInput"
import { useProjectDocuments } from "@/features/chat/useProjectDocuments"

const { loadFileViewerText, uploadFile, attachReference, addDocument } = vi.hoisted(() => ({
  loadFileViewerText: vi.fn(), uploadFile: vi.fn(), attachReference: vi.fn(), addDocument: vi.fn(),
}))
vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client")>(),
  loadFileViewerText,
  uploadFile,
  attachReference,
  addDocument,
}))
// The lists are not under test
vi.mock("@/hooks/useResource", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/hooks/useResource")>(),
  useQuietResource: () => undefined,
  useQuietResourceFamily: () => ({}),
}))
// jsdom cannot rasterize
vi.mock("@/lib/canvasExport", () => ({ renderCanvasToJpeg: async () => new Blob(["jpeg"], { type: "image/jpeg" }) }))

const EMPTY_CANVAS = { version: 1, strokes: [], texts: [], frames: [], attachments: [] }
const WINDOW_ONLY_CANVAS = JSON.stringify({
  ...EMPTY_CANVAS,
  attachments: [{ id: "inner", kind: "canvas", path: "/repo/inner.canvas", x: 0, y: 0, width: 600, height: 400 }],
})
const IMAGE_CANVAS = JSON.stringify({
  ...EMPTY_CANVAS,
  frames: [{ id: "image", kind: "image", path: "/repo/image.png", x: 0, y: 0, width: 100, height: 100 }],
})
const INK_CANVAS = {
  ...EMPTY_CANVAS,
  strokes: [{ id: "stroke", points: [[0, 0, 0.5], [10, 10, 0.5]], color: "#000000", size: 4 }],
}
const INK_AND_WINDOW_CANVAS = JSON.stringify({
  ...INK_CANVAS,
  attachments: [{ id: "notes", kind: "document", path: "/repo/notes.md", x: 0, y: 0, width: 600, height: 400 }],
})
const UPLOADED = { name: "board.jpg" }

const addAttachment = vi.fn()

function renderPicker(projectSlug: string | null = null) {
  const chatInputRef = { current: { addAttachment } as unknown as ChatInputHandle }
  const track = <T,>(work: () => Promise<T>) => work()
  return renderHook(() => useProjectDocuments({ isActive: true, chatShown: true, projectSlug, chatId: "chat", chatInputRef, track })).result
}

beforeEach(() => {
  loadFileViewerText.mockResolvedValue(IMAGE_CANVAS)
  uploadFile.mockResolvedValue(UPLOADED)
})
afterEach(() => {
  cleanup()
  vi.resetAllMocks()
})

it.each([
  ["has nothing to draw", () => loadFileViewerText.mockResolvedValue(WINDOW_ONLY_CANVAS)],
  ["cannot be read", () => loadFileViewerText.mockRejectedValue(new Error("gone"))],
  ["fails to upload", () => uploadFile.mockRejectedValue(new Error("too large"))],
])("yields a message and no attachment when the canvas %s", async (_case, arrange) => {
  arrange()
  const picker = renderPicker()

  await act(() => picker.current.handleDocumentSelect("/repo/board.canvas"))

  expect(picker.current.attachError).toContain("board.canvas")
  expect(addAttachment).not.toHaveBeenCalled()
})

it.each([
  ["ink and a window", INK_AND_WINDOW_CANVAS, "windows are left out"],
  ["ink only", JSON.stringify(INK_CANVAS), ""],
])("attaches a canvas with %s and says what its picture leaves out", async (_case, text, notice) => {
  loadFileViewerText.mockResolvedValue(text)
  const picker = renderPicker()

  await act(() => picker.current.handleDocumentSelect("/repo/board.canvas"))

  expect(addAttachment).toHaveBeenCalledWith(UPLOADED)
  if (notice) expect(picker.current.attachError).toContain(notice)
  else expect(picker.current.attachError).toBe("")
})

it.each([
  { action: "attach", request: attachReference, act: "handleDocumentSelect" },
  { action: "add to the project", request: addDocument, act: "handleAddDocToProject" },
] as const)("tells why a document failed to $action, until one succeeds", async ({ request, act: choose }) => {
  request.mockRejectedValueOnce(new Error("permission denied"))
  const picker = renderPicker("frogs")

  await act(() => picker.current[choose]("/repo/notes.md"))
  expect(picker.current.attachError).toMatch(/notes\.md.*permission denied/)

  await act(() => picker.current[choose]("/repo/notes.md"))
  expect(picker.current.attachError).toBe("")
})

it("clears the message with the next choice", async () => {
  uploadFile.mockRejectedValueOnce(new Error("too large"))
  const picker = renderPicker()
  await act(() => picker.current.handleDocumentSelect("/repo/board.canvas"))
  expect(picker.current.attachError).not.toBe("")

  await act(() => picker.current.handleDocumentSelect("/repo/board.canvas"))

  expect(picker.current.attachError).toBe("")
  expect(addAttachment).toHaveBeenCalledWith(UPLOADED)
})
