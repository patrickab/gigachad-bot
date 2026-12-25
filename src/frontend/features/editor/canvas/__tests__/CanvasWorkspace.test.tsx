// The scratch canvas:
// - Save As: a refused name must cost neither the drawing nor the document that has the name
// - Several tabs share one stored scratch: closing a tab stores its unstored drawing, never an older copy
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { CanvasWorkspace } from "@/features/editor/canvas/CanvasWorkspace"
import { emptyCanvasDoc, serializeCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { readStorage, writeStorage } from "@/lib/storage"

const api = vi.hoisted(() => ({
  createDocument: vi.fn(async (_scope: string, name: string, _content: string) => ({ path: `note/${name}`, name, mime: "application/json" })),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => true,
}))
vi.mock("@/features/editor/canvas/CanvasEditor", () => ({
  CanvasEditor: ({ doc, onChange }: { doc: CanvasDocument; onChange: (doc: CanvasDocument) => void }) => <>
    <output aria-label="Drawing">{serializeCanvasDoc(doc)}</output>
    <input aria-label="Draw at" onChange={(e) => onChange(drawingAt(Number(e.target.value)))} />
  </>,
}))

const DEBOUNCE_ELAPSED_MS = 600

function drawingAt(centerX: number): CanvasDocument {
  return { ...emptyCanvasDoc(), viewport: { scale: 2, centerX, centerY: 8 } }
}

function openTab() {
  const tab = render(<CanvasWorkspace selected={null} slug={null} onCloseEditor={() => {}} onCreated={() => {}} />)
  const draw = (centerX: number) => {
    fireEvent.change(within(tab.container).getByLabelText("Draw at"), { target: { value: String(centerX) } })
  }
  return { draw, close: tab.unmount }
}

const waitForDebounce = () => act(() => vi.advanceTimersByTime(DEBOUNCE_ELAPSED_MS))
const storedScratch = () => readStorage("scratch-canvas-doc")

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => { stored.set(key, value) } })
  writeStorage("scratch-canvas-doc", serializeCanvasDoc(drawingAt(7)))
})
afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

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
  await waitFor(() => expect(storedScratch()).toBe(serializeCanvasDoc(emptyCanvasDoc())))
})

it.each([
  { firstTab: "never drew", hasDrawn: false },
  { firstTab: "drew and stored before", hasDrawn: true },
])("keeps the second tab's drawing when the first tab, which $firstTab, closes", ({ hasDrawn }) => {
  vi.useFakeTimers()
  const first = openTab()
  const second = openTab()
  if (hasDrawn) first.draw(20)
  waitForDebounce()
  second.draw(30)
  waitForDebounce()

  first.close()

  expect(storedScratch()).toBe(serializeCanvasDoc(drawingAt(30)))
})

it("stores a drawing made right before the tab closes", () => {
  vi.useFakeTimers()
  const tab = openTab()
  tab.draw(40)

  tab.close()

  expect(storedScratch()).toBe(serializeCanvasDoc(drawingAt(40)))
})
