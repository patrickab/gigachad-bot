// The scratch canvas:
// - Save As: a refused name must cost neither the drawing nor the document that has the name
// - Several tabs share one stored scratch: closing a tab stores its unstored drawing, never an older copy,
//   and saving a change keeps what another tab stored meanwhile
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { useState } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { CanvasWorkspace } from "@/features/editor/canvas/CanvasWorkspace"
import { emptyCanvasDoc, parseCanvasDoc, serializeCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { readStorage, writeStorage } from "@/lib/storage"

const tab = vi.hoisted(() => ({ isActive: true }))
const api = vi.hoisted(() => ({
  createDocument: vi.fn(async (_scope: string, name: string, _content: string) => ({ path: `note/${name}`, name, mime: "application/json" })),
}))
vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<typeof import("@/lib/client/api")>(), ...api }))
vi.mock("@/contexts/TabContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => tab.isActive,
}))
vi.mock("@/features/editor/canvas/CanvasEditor", () => ({
  CanvasEditor: ({ doc, onChange }: { doc: CanvasDocument; onChange: (doc: CanvasDocument) => void }) => <>
    <output aria-label="Drawing">{serializeCanvasDoc(doc)}</output>
    <input aria-label="Draw at" onChange={(e) => onChange(drawingAt(Number(e.target.value)))} />
    <input aria-label="Add stroke" onChange={(e) => onChange({ ...doc, strokes: [...doc.strokes, stroke(e.target.value)] })} />
    <input aria-label="Turn to page" onChange={(e) => onChange({ ...doc, attachments: doc.attachments.map((a) => a.kind === "pdf" ? { ...a, page: Number(e.target.value) } : a) })} />
    <input aria-label="Add inline stroke" onChange={(e) => onChange({
      ...doc,
      attachments: doc.attachments.map((a) => a.kind === "canvas" && a.canvas
        ? { ...a, canvas: { ...a.canvas, strokes: [...a.canvas.strokes, stroke(e.target.value)] } }
        : a),
    })} />
  </>,
}))

const DEBOUNCE_ELAPSED_MS = 600

function drawingAt(centerX: number): CanvasDocument {
  return { ...emptyCanvasDoc(), viewport: { scale: 2, centerX, centerY: 8 } }
}

function stroke(id: string) {
  return { id, points: [[0, 0]], color: "#000", width: 2 }
}

const strokeIds = (serialized: string | null) => parseCanvasDoc(serialized!).strokes.map(({ id }) => id)

function openTab() {
  const tab = render(<CanvasWorkspace slug={null} onCreated={() => {}} />)
  const draw = (centerX: number) => {
    fireEvent.change(within(tab.container).getByLabelText("Draw at"), { target: { value: String(centerX) } })
  }
  const addStroke = (id: string) => {
    fireEvent.change(within(tab.container).getByLabelText("Add stroke"), { target: { value: id } })
  }
  const type = (label: string, value: string) => {
    fireEvent.change(within(tab.container).getByLabelText(label), { target: { value } })
  }
  const shownStrokes = () => strokeIds(within(tab.container).getByLabelText("Drawing").textContent)
  return { draw, addStroke, type, shownStrokes, close: tab.unmount }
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
  render(<CanvasWorkspace slug={null} onCreated={onCreated} />)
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
  await waitFor(() => expect(onCreated).toHaveBeenCalledWith("note/board 2.canvas"))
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

it("stores and shows a stroke drawn here next to one another tab stored meanwhile", () => {
  vi.useFakeTimers()
  const first = openTab()
  const second = openTab()
  first.addStroke("first")
  waitForDebounce()

  second.addStroke("second")
  waitForDebounce()

  expect(strokeIds(storedScratch()).sort()).toEqual(["first", "second"])
  expect(second.shownStrokes().sort()).toEqual(["first", "second"])
})

it("stores this tab's page turn and inline stroke when another tab stored meanwhile", () => {
  vi.useFakeTimers()
  const box = { x: 0, y: 0, width: 100 }
  writeStorage("scratch-canvas-doc", serializeCanvasDoc({ ...emptyCanvasDoc(), attachments: [
    { ...box, id: "slides", kind: "pdf", path: "/slides.pdf", page: 1 },
    { ...box, id: "inline", kind: "canvas", canvas: emptyCanvasDoc() },
  ] }))
  const first = openTab()
  const second = openTab()
  first.type("Add inline stroke", "first")
  waitForDebounce()

  second.type("Turn to page", "3")
  second.type("Add inline stroke", "second")
  waitForDebounce()

  const [slides, inline] = parseCanvasDoc(storedScratch()!).attachments
  expect(slides).toMatchObject({ page: 3 })
  expect(inline.kind === "canvas" && inline.canvas?.strokes.map(({ id }) => id)).toEqual(["first", "second"])
})

it("leaves a stroke another tab stored meanwhile in the scratch when saving under a name", async () => {
  const onCreated = vi.fn()
  render(<CanvasWorkspace slug={null} onCreated={onCreated} />)
  fireEvent.change(screen.getByLabelText("Add stroke"), { target: { value: "named" } })
  await waitFor(() => expect(strokeIds(storedScratch())).toEqual(["named"]))
  const otherTabDoc = parseCanvasDoc(storedScratch()!)
  writeStorage("scratch-canvas-doc", serializeCanvasDoc({ ...otherTabDoc, strokes: [...otherTabDoc.strokes, stroke("other")] }))

  fireEvent.keyDown(document, { key: "s", altKey: true })
  const name = await screen.findByLabelText("Save Canvas")
  fireEvent.change(name, { target: { value: "board" } })
  fireEvent.submit(name.closest("form")!)

  await waitFor(() => expect(strokeIds(storedScratch())).toEqual(["other"]))
  expect(strokeIds(api.createDocument.mock.lastCall![2])).toEqual(["named"])
})

/** The scratch canvas as a tab holds it: saving it shows the named canvas in its place. */
function TabSavingScratch() {
  const [isSaved, setIsSaved] = useState(false)
  return !isSaved && <CanvasWorkspace slug={null} onCreated={() => setIsSaved(true)} />
}

it("leaves an empty scratch when saving under a name unmounts the canvas right away", async () => {
  render(<TabSavingScratch />)

  fireEvent.keyDown(document, { key: "s", altKey: true })
  const name = await screen.findByLabelText("Save Canvas")
  fireEvent.change(name, { target: { value: "board" } })
  fireEvent.submit(name.closest("form")!)

  await waitFor(() => expect(screen.queryByLabelText("Drawing")).not.toBeInTheDocument())
  expect(storedScratch()).toBe(serializeCanvasDoc(emptyCanvasDoc()))
})

it("stores a drawing made right before the tab closes", () => {
  vi.useFakeTimers()
  const tab = openTab()
  tab.draw(40)

  tab.close()

  expect(storedScratch()).toBe(serializeCanvasDoc(drawingAt(40)))
})

it("opens Save As outside the canvas, which lies under the sidebar, and takes it along when its tab leaves the front", async () => {
  const { container, rerender } = render(<div><CanvasWorkspace slug={null} onCreated={() => {}} /></div>)
  fireEvent.keyDown(document, { key: "s", altKey: true })
  expect(container).not.toContainElement(await screen.findByLabelText("Save Canvas"))
  tab.isActive = false
  try {
    rerender(<div><CanvasWorkspace slug={null} onCreated={() => {}} /></div>)
    await waitFor(() => expect(screen.queryByLabelText("Save Canvas")).toBeNull())
  } finally {
    tab.isActive = true
  }
})
