// Save As of the scratch canvas: a refused name must cost neither the drawing nor the document that has the name.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { CanvasWorkspace } from "@/features/editor/canvas/CanvasWorkspace"
import { emptyCanvasDoc, serializeCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { writeStorage } from "@/lib/storage"

const api = vi.hoisted(() => ({
  createDocument: vi.fn(async (_scope: string, name: string, _content: string) => ({ path: `note/${name}`, name, mime: "application/json" })),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => true,
}))
vi.mock("@/features/editor/canvas/CanvasEditor", () => ({
  CanvasEditor: ({ doc }: { doc: CanvasDocument }) => <output aria-label="Drawing">{serializeCanvasDoc(doc)}</output>,
}))

const drawing: CanvasDocument = { ...emptyCanvasDoc(), viewport: { scale: 2, centerX: 7, centerY: 8 } }

beforeEach(() => writeStorage("scratch-canvas-doc", serializeCanvasDoc(drawing)))

it("keeps drawing and dialog when the name is taken and saves under another one", async () => {
  api.createDocument.mockRejectedValueOnce(new Error("A document with that name already exists there"))
  const onCreated = vi.fn()
  render(<CanvasWorkspace selected={null} slug={null} onCloseEditor={() => {}} onCreated={onCreated} />)
  const drawn = screen.getByLabelText("Drawing").textContent

  fireEvent.keyDown(document, { key: "s", altKey: true })
  const name = await screen.findByLabelText("Save Canvas")
  fireEvent.change(name, { target: { value: "board" } })
  fireEvent.submit(name.closest("form")!)

  expect(await screen.findByRole("alert")).toHaveTextContent("already exists")
  expect(name).toHaveValue("board")
  expect(screen.getByLabelText("Drawing")).toHaveTextContent(drawn!)
  expect(onCreated).not.toHaveBeenCalled()

  fireEvent.change(name, { target: { value: "board 2" } })
  fireEvent.submit(name.closest("form")!)
  await waitFor(() => expect(onCreated).toHaveBeenCalledWith({ path: "note/board 2.canvas", scope: "" }))
  expect(api.createDocument).toHaveBeenLastCalledWith("", "board 2.canvas", drawn)
})
