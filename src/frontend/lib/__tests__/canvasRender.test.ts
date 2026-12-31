import { afterEach, expect, it, vi } from "vitest"
import { renderCanvasToJpeg } from "@/lib/canvasExport"
import { renderCanvasTextToJpeg } from "@/lib/canvasRender"

vi.mock("@/lib/canvasExport", () => ({ renderCanvasToJpeg: vi.fn(async () => new Blob()) }))
afterEach(() => { vi.clearAllMocks() })

const { fetchBytes } = vi.hoisted(() => ({ fetchBytes: vi.fn() }))
vi.mock("@/lib/client", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client")>(),
  fetchBytes,
}))

it("renders a canvas holding only windows to null and fetches nothing", async () => {
  const windowRect = { x: 0, y: 0, width: 720, height: 480 }
  const attachments = [
    { id: "document", kind: "document", path: "/repo/notes.md", ...windowRect },
    { id: "canvas", kind: "canvas", path: "/repo/inner.canvas", ...windowRect },
    { id: "architecture", kind: "architecture-graph", path: "graph/project/", ...windowRect },
    { id: "pdf", kind: "pdf", path: "/repo/paper.pdf", ...windowRect },
  ]
  const text = JSON.stringify({ version: 1, strokes: [], texts: [], frames: [], attachments })

  expect(await renderCanvasTextToJpeg(text)).toBeNull()
  expect(fetchBytes).not.toHaveBeenCalled()
})

it("hands a canvas holding only shapes to the picture", async () => {
  const shapes = [{ id: "a", kind: "box", x: 0, y: 0, width: 100, height: 60, text: "Start", color: "blue", fill: "tint" }]
  const text = JSON.stringify({ version: 1, strokes: [], texts: [], frames: [], attachments: [], shapes, connections: [] })

  expect(await renderCanvasTextToJpeg(text)).not.toBeNull()
  expect(vi.mocked(renderCanvasToJpeg).mock.calls[0]![4]).toMatchObject({ shapes })
})
