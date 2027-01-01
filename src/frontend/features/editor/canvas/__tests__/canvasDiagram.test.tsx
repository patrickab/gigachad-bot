// Diagrams on the canvas as a user draws them: placing, connecting, labelling, deleting and the pen's held shapes.
import { act, fireEvent, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { CanvasDocument, CanvasShape } from "@/lib/domain/canvasDocument"
import { connectionEnds, connectionLine, shapeAt } from "@/lib/domain/diagramGeometry"
import { scaleDrawn } from "@/features/editor/canvas/selection/canvasSelection"
import { strokePath } from "@/lib/drawing"
import { inkLayer, pickTool, renderCanvas, setUpPointerInput } from "./canvasHarness"

vi.mock("@/lib/client/streams/syncStream", () => ({ subscribeSync: () => () => {} }))

const shape = (id: string, x: number, y: number): CanvasShape => ({ id, kind: "box", x, y, width: 100, height: 60, text: id, color: "blue", fill: "tint" })

// The view starts with canvas point 0, 0 at the client's corner, at half size (jsdom measures every element as 0 wide)
const at = (x: number, y: number) => ({ clientX: x * 0.5, clientY: y * 0.5, button: 0, buttons: 1, pointerId: 1, pointerType: "mouse" })

setUpPointerInput()

/** Whether an SVG element takes presses, by its own or the nearest inherited `pointer-events`. */
function isPressable(element: Element): boolean {
  const own = element.closest<SVGElement>('[style*="pointer-events"]')?.style.pointerEvents
  return own !== "none"
}

function drag(target: Element, from: [number, number], to: [number, number]) {
  fireEvent.pointerDown(target, at(...from))
  fireEvent.pointerMove(window, at(...to))
  fireEvent.pointerUp(window, at(...to))
}

it("keeps the size of a small shape that is only moved", () => {
  const small = { ...shape("small", 0, 0), width: 32, height: 10 }
  const box = { x: 0, y: 0, w: 32, h: 10 }
  const originals = { strokes: [], shapes: [small], connections: [] }
  expect(scaleDrawn(originals, originals, box, { ...box, x: 5 }).shapes).toMatchObject([{ x: 5, width: 32, height: 10 }])
})

it("finds the shape a see-through outline surrounds, but none hidden under a filled one", () => {
  const inner = shape("inner", 100, 100)
  const around = { ...shape("around", 0, 0), width: 400, height: 400 }
  const outline: CanvasShape = { ...around, fill: "none" }
  const centre = { x: 150, y: 130 }
  expect(shapeAt([inner, outline], centre)?.id).toBe("inner")
  expect(shapeAt([inner, outline], { x: 300, y: 300 })?.id).toBe("around")
  expect(shapeAt([inner, around], centre)?.id).toBe("around")
  expect(shapeAt([around, { ...inner, fill: "none" }], centre)?.id).toBe("inner")
})

describe("canvas diagram", () => {
  it("lets presses through an unfilled shape, except on its outline and text", () => {
    const outline: CanvasShape = { ...shape("around", 0, 0), fill: "none", text: "" }
    const { container } = renderCanvas({ shapes: [outline, { ...outline, id: "labelled", text: "Label" }] })
    const pressedAreas = (id: string) => [...container.querySelectorAll<SVGElement>(`[data-shape="${id}"] > *`)]
      .map((element) => element.style.pointerEvents).filter((value) => value && value !== "none")
    expect(pressedAreas("around")).toEqual(["stroke"])
    expect(pressedAreas("labelled")).toEqual(["stroke", "all"])
  })

  it("starts no lasso from the tool button while a shape is being placed", () => {
    vi.useFakeTimers()
    try {
      const { container } = renderCanvas()
      pickTool("Box")
      fireEvent.pointerDown(screen.getByTestId("diagram-placement"), { ...at(100, 100), button: 1, buttons: 4 })
      act(() => { vi.advanceTimersByTime(1000) })
      expect(screen.queryByTestId("diagram-placement")).toBeNull()
      expect(screen.queryByLabelText("Put away Lasso")).toBeNull()
      const layer = inkLayer(container)
      const before = layer.innerHTML
      fireEvent.pointerMove(layer, { ...at(300, 300), buttons: 0 })
      expect(layer.innerHTML).toBe(before)
    } finally {
      vi.useRealTimers()
    }
  })

  it("keeps the redo steps when the current colour or fill is chosen again", () => {
    const { container, doc } = renderCanvas({ shapes: [shape("a", 0, 0)] })
    fireEvent.click(container.querySelector('[data-shape="a"]')!)
    fireEvent.click(screen.getByLabelText("Colour red"))
    fireEvent.click(screen.getByLabelText("Undo"))
    fireEvent.click(container.querySelector('[data-shape="a"]')!)
    fireEvent.click(screen.getByLabelText("Colour blue"))
    fireEvent.click(screen.getByLabelText("Tinted"))
    fireEvent.click(screen.getByLabelText("Redo"))
    expect(doc().shapes).toMatchObject([{ color: "red" }])
  })

  it("draws a box as large as the drag and writes into it", () => {
    const { doc } = renderCanvas()
    pickTool("Box")
    drag(screen.getByTestId("diagram-placement"), [100, 100], [300, 200])
    fireEvent.change(screen.getByLabelText("Shape text"), { target: { value: "Start" } })
    expect(doc().shapes).toMatchObject([{ kind: "box", x: 100, y: 100, width: 200, height: 100, text: "Start" }])
  })

  it("connects two shapes by dragging a dot from one to the other", () => {
    const { container, doc } = renderCanvas({ shapes: [shape("a", 0, 0), shape("b", 400, 0)] })
    fireEvent.click(container.querySelector('[data-shape="a"]')!)
    drag(container.querySelector('[data-connect="right"]')!, [110, 30], [450, 30])
    expect(doc().connections).toMatchObject([{ from: "a", to: "b" }])
  })

  it("adds a connected box where a connection ends in empty space, undone in one step", () => {
    const { container, doc } = renderCanvas({ shapes: [shape("a", 0, 0)] })
    fireEvent.click(container.querySelector('[data-shape="a"]')!)
    drag(container.querySelector('[data-connect="right"]')!, [110, 30], [500, 300])
    expect(doc().shapes).toHaveLength(2)
    expect(doc().connections).toMatchObject([{ from: "a", to: doc().shapes[1]!.id }])
    fireEvent.click(screen.getByLabelText("Undo"))
    expect(doc()).toMatchObject({ shapes: [{ id: "a" }], connections: [] })
  })

  it("deletes a shape together with its connections", () => {
    const { container, doc } = renderCanvas({
      shapes: [shape("a", 0, 0), shape("b", 400, 0)],
      connections: [{ id: "c", from: "a", to: "b", color: "blue" }],
    })
    fireEvent.click(container.querySelector('[data-shape="a"]')!)
    fireEvent.keyDown(container.querySelector('[tabindex="0"]')!, { key: "Delete" })
    expect(doc()).toMatchObject({ shapes: [{ id: "b" }], connections: [] })
  })

  it("opens a nested canvas stored before diagrams existed", () => {
    const legacy = { version: 1, frames: [], strokes: [], attachments: [], texts: [] } as unknown as CanvasDocument
    const { container } = renderCanvas({ attachments: [{ id: "nested", kind: "canvas", canvas: legacy, x: 0, y: 0, width: 400, height: 300 }] })
    expect(container.querySelectorAll("[data-canvas-editor]")).toHaveLength(2)
  })

  it.each(["Pen", "Eraser", "Lasso"])("lets no part of a shape or connection take a press from the tool: %s", (tool) => {
    const { container } = renderCanvas({
      shapes: [shape("a", 0, 0), shape("b", 400, 0)],
      connections: [{ id: "c", from: "a", to: "b", color: "blue" }],
    })
    const takesPress = () => [...container.querySelectorAll("[data-shape] path, [data-connection] path")].filter(isPressable)
    expect(takesPress()).toHaveLength(3)
    pickTool(tool)
    expect(takesPress()).toEqual([])
  })

  it("leaves a shape in place when Space is held to pan", () => {
    const { container, doc } = renderCanvas({ shapes: [shape("a", 0, 0)] })
    fireEvent.keyDown(window, { code: "Space", key: " " })
    drag(container.querySelector('[data-shape="a"]')!, [50, 30], [150, 130])
    fireEvent.keyUp(window, { code: "Space", key: " " })
    fireEvent.click(container.querySelector('[data-shape="a"]')!)
    expect(doc().shapes).toMatchObject([{ x: 0, y: 0 }])
    expect(screen.queryByLabelText("Delete shape")).toBeNull()
  })

  it("starts a text note with the first letter typed after another client deleted the selected shape", () => {
    const { container, doc, changeRemotely } = renderCanvas({ shapes: [shape("a", 0, 0)] })
    fireEvent.click(container.querySelector('[data-shape="a"]')!)
    changeRemotely((current) => ({ ...current, shapes: [] }))
    fireEvent.keyDown(container.querySelector('[tabindex="0"]')!, { key: "h" })
    expect(doc().texts).toMatchObject([{ text: "h" }])
  })

  it("moves the view from the overview only by a drag that began there", () => {
    const canvasWidth = vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(1000)
    renderCanvas({ shapes: [shape("a", 0, 0)] })
    expect(screen.queryByLabelText("Map of the canvas")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Overview" }))
    const overview = screen.getByLabelText("Map of the canvas")
    const before = overview.innerHTML
    fireEvent.pointerMove(overview, at(40, 40))
    expect(overview.innerHTML).toBe(before)
    fireEvent.pointerDown(overview, at(40, 40))
    const afterPress = overview.innerHTML
    fireEvent.pointerMove(overview, at(120, 80))
    expect(overview.innerHTML).not.toBe(afterPress)
    canvasWidth.mockRestore()
  })

  it("keeps the selected shape when Delete is pressed inside a window", () => {
    const { container, doc } = renderCanvas({
      shapes: [shape("a", 0, 0)],
      attachments: [{ id: "graph", kind: "architecture-graph", path: "graph/project/", x: 300, y: 0, width: 400, height: 300 }],
    })
    fireEvent.click(container.querySelector('[data-shape="a"]')!)
    fireEvent.keyDown(container.querySelector("[data-canvas-attachment]")!, { key: "Delete" })
    expect(doc().shapes).toHaveLength(1)
  })

  it("leaves Enter to a focused button of the selection bar", () => {
    const { container } = renderCanvas({ shapes: [shape("a", 0, 0)] })
    fireEvent.click(container.querySelector('[data-shape="a"]')!)
    const isDefaultKept = fireEvent.keyDown(screen.getByLabelText("Delete shape"), { key: "Enter" })
    expect(isDefaultKept).toBe(true)
    expect(screen.queryByLabelText("Shape text")).toBeNull()
  })

  describe("a lasso around shapes and ink", () => {
    const connected = {
      shapes: [shape("a", 0, 0), shape("b", 400, 0), shape("outside", 0, 600)],
      connections: [{ id: "inner", from: "a", to: "b", color: "blue" as const }, { id: "leaving", from: "b", to: "outside", color: "blue" as const }],
      strokes: [{ id: "ink", points: [[200, 100, 0.5], [240, 100, 0.5]], color: "#000000", width: 2 }],
    }
    const idsOf = (items: { id: string }[]) => items.map(({ id }) => id)

    function lassoUpperRow() {
      const canvas = renderCanvas(connected)
      pickTool("Lasso")
      const layer = inkLayer(canvas.container)
      fireEvent.pointerDown(layer, at(-20, -20))
      for (const [x, y] of [[520, -20], [520, 200], [-20, 200]] as const) fireEvent.pointerMove(layer, at(x, y))
      fireEvent.pointerUp(layer, at(-20, 200))
      return canvas
    }

    it("moves them together, undone in one step", () => {
      document.elementFromPoint = () => null
      const { container, doc } = lassoUpperRow()
      drag(container.querySelector('path[style*="grab"]')!, [300, 150], [350, 180])
      Reflect.deleteProperty(document, "elementFromPoint")
      expect(doc().shapes).toMatchObject([{ x: 50, y: 30, width: 100, height: 60 }, { x: 450, y: 30 }, { x: 0, y: 600 }])
      expect(doc().strokes[0]!.points[0]!.slice(0, 2)).toEqual([250, 130])
      fireEvent.click(screen.getByLabelText("Undo"))
      expect(doc()).toMatchObject(connected)
    })

    it("shows the ink at the dragged place before the release, without writing it", () => {
      const { container, doc } = lassoUpperRow()
      fireEvent.pointerDown(container.querySelector('path[style*="grab"]')!, at(300, 150))
      fireEvent.pointerMove(window, at(350, 180))
      const drawings = [...container.querySelectorAll(`path[d="${strokePath(connected.strokes[0]!)}"]`)]
      expect(drawings.map((path) => [path.getAttribute("fill"), path.closest("g[transform]")!.getAttribute("transform")]))
        .toEqual([["var(--ink)", "translate(50,30)"], ["none", "translate(50,30)"]])
      expect(doc().strokes).toEqual(connected.strokes)
    })

    it("deletes them with every connection they had", () => {
      const { container, doc } = lassoUpperRow()
      fireEvent.keyDown(container.querySelector('[tabindex="0"]')!, { key: "Delete" })
      expect(idsOf(doc().shapes)).toEqual(["outside"])
      expect(doc()).toMatchObject({ connections: [], strokes: [] })
    })

    it("copies nothing once another client deleted them, keeping the document", () => {
      const { doc, changeRemotely } = lassoUpperRow()
      changeRemotely((current) => ({ ...current, strokes: [], shapes: [], connections: [] }))
      const before = doc()
      const copy = screen.queryByLabelText("Copy selection")
      if (copy) fireEvent.click(copy)
      expect(doc()).toBe(before)
    })

    it("copies them with the connections among them", () => {
      const { doc } = lassoUpperRow()
      fireEvent.click(screen.getByLabelText("Copy selection"))
      const [copyOfA, copyOfB] = doc().shapes.slice(3)
      expect(doc().shapes).toHaveLength(5)
      expect(doc().strokes).toHaveLength(2)
      expect(doc().connections.slice(2)).toMatchObject([{ from: copyOfA!.id, to: copyOfB!.id }])
    })
  })

  describe("the eraser", () => {
    /** What is left after erasing at one point, as ids. */
    function eraseAt(x: number, y: number) {
      const { container, doc } = renderCanvas({
        shapes: [shape("a", 0, 0), { ...shape("b", 400, 0), height: 200 }],
        connections: [{ id: "c", from: "a", to: "b", color: "blue" }],
        strokes: [{ id: "ink", points: [[440, 100, 0.5], [460, 100, 0.5]], color: "#000000", width: 2 }],
      })
      pickTool("Eraser")
      fireEvent.pointerDown(inkLayer(container), at(x, y - 1))
      fireEvent.pointerMove(inkLayer(container), at(x, y))
      return [...doc().shapes, ...doc().connections, ...doc().strokes].map(({ id }) => id)
    }

    it.each([
      { touched: "a shape's outline", x: 0, y: 30, left: ["b", "ink"] },
      { touched: "a connection", x: 250, y: 65, left: ["a", "b", "ink"] },
      { touched: "ink inside a shape", x: 450, y: 100, left: ["a", "b", "c"] },
    ])("removes only what it touches: $touched", ({ x, y, left }) => {
      expect(eraseAt(x, y)).toEqual(left)
    })
  })

  describe("a pen held still", () => {
    beforeEach(() => { vi.useFakeTimers() })
    afterEach(() => { vi.useRealTimers() })

    const drawHeld = (container: Element, points: [number, number][]) => {
      const layer = inkLayer(container).parentElement!
      const pen = (point: [number, number]) => ({ ...at(...point), pointerType: "pen" })
      fireEvent.pointerDown(layer, pen(points[0]!))
      for (const point of points.slice(1)) fireEvent.pointerMove(layer, pen(point))
      act(() => { vi.advanceTimersByTime(600) })
      fireEvent.pointerUp(layer, pen(points.at(-1)!))
    }

    it("turns a closed outline into its shape", () => {
      const { container, doc } = renderCanvas()
      drawHeld(container, [[100, 100], [300, 100], [300, 200], [100, 200], [100, 104]])
      expect(doc().strokes).toEqual([])
      expect(doc().shapes).toMatchObject([{ kind: "box", x: 100, y: 100, width: 200, height: 100, fill: "none" }])
    })

    it("turns a line between two shapes into a connection", () => {
      const { container, doc } = renderCanvas({ shapes: [shape("a", 0, 0), shape("b", 400, 0)] })
      drawHeld(container, [[105, 30], [250, 34], [395, 30]])
      expect(doc().strokes).toEqual([])
      expect(doc().connections).toMatchObject([{ from: "a", to: "b" }])
    })

    it("connects two shapes inside a later unfilled one", () => {
      const around: CanvasShape = { ...shape("around", -100, -100), kind: "ellipse", width: 700, height: 300, fill: "none" }
      const { container, doc } = renderCanvas({ shapes: [shape("a", 0, 0), shape("b", 400, 0), around] })
      drawHeld(container, [[105, 30], [250, 34], [395, 30]])
      expect(doc().connections).toMatchObject([{ from: "a", to: "b" }])
    })
  })
})

describe("the line of a connection", () => {
  const box = (id: string, x: number, y: number): CanvasShape => ({ id, kind: "box", x, y, width: 100, height: 60, text: "", color: "grey", fill: "tint" })
  const lineTo = (x: number, y: number) =>
    connectionLine(connectionEnds([box("a", 0, 0), box("b", x, y)], [{ id: "c", from: "a", to: "b", color: "grey" }]).get("c")!)

  it.each([40, 10, 8, 0])("points at its target across a gap of %i", (gap) => {
    const right = lineTo(100 + gap, 0)
    expect([right.tip.x - right.behindTip.x, right.tip.y - right.behindTip.y]).toEqual([1, 0])
    expect(right.tip.x).toBeGreaterThanOrEqual(right.points[0]![0]!)
    const up = lineTo(0, -60 - gap)
    expect([up.tip.x - up.behindTip.x, up.tip.y - up.behindTip.y]).toEqual([0, -1])
    expect(up.tip.y).toBeLessThanOrEqual(up.points[0]![1]!)
  })

  it("carries its label when the shapes are nearly aligned", () => {
    const { points, labelPoint } = lineTo(300, 11)
    expect(labelPoint.y).toBe(points[0]![1])
  })
})
