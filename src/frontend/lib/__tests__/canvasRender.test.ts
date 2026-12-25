// What the picture of a saved canvas is made of: its windows are neither fetched nor drawn.
import { expect, it, vi } from "vitest"
import { renderCanvasTextToJpeg } from "@/lib/canvasRender"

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
