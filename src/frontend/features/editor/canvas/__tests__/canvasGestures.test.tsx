/**
 * Pointer and typing gestures of the real CanvasEditor: where dragged ink lands, when an erase ends,
 * and what one undo step holds.
 *
 * jsdom has neither PointerEvent nor pointer capture nor layout: the first two are stubbed below, and
 * every element sits at 0, 0.
 */
import { useState } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render } from "@testing-library/react"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { emptyCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"
import type { StrokeData } from "@/lib/drawing"

vi.mock("@/lib/client/api", () => ({
  canvasEndpoint: (key: string) => key,
  listProjectDocuments: async () => [],
  listNotes: async () => [],
  writeBinaryDocument: async () => ({ path: "pasted.png" }),
  projectDocumentUrl: () => "",
}))
vi.mock("@/lib/client/streams/changes", () => ({ syncCursorReady: () => Promise.resolve(), subscribeToChanges: () => () => {} }))
vi.mock("@/components/content/LaTeXMarkdown", () => ({
  LaTeXMarkdown: ({ content }: { content: string }) => <div data-testid="note-markdown">{content}</div>,
}))

import { CanvasEditor } from "@/features/editor/canvas/CanvasEditor"

const noop = () => {}
const activeTab: TabContextValue = {
  tab: { id: "t1", chatId: "c1", historyFile: null, title: null, config: DEFAULT_TAB_CONFIG, projectSlug: null, chatProjectSlug: null, workspaceItem: { kind: "scratch", path: "", projectSlug: null }, itemHidden: false },
  isActive: true,
  setModeLabel: noop, updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
}

const capturedBy = new Map<number, Element>()

beforeEach(() => {
  capturedBy.clear()
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} })
  vi.stubGlobal("PointerEvent", class extends MouseEvent {
    pointerType: string
    pointerId: number
    constructor(type: string, init: PointerEventInit = {}) {
      super(type, init)
      this.pointerType = init.pointerType ?? "mouse"
      this.pointerId = init.pointerId ?? 1
    }
  })
  Element.prototype.setPointerCapture = function (pointerId) { capturedBy.set(pointerId, this) }
})
afterEach(() => {
  vi.unstubAllGlobals()
  Reflect.deleteProperty(Element.prototype, "setPointerCapture")
  Reflect.deleteProperty(document, "elementFromPoint")
})

/** The editor on `initialDoc`. `changeRemotely` edits the document as another client's change arrives: past the editor. */
function renderCanvas(initialDoc: Partial<CanvasDocument>, slug?: string) {
  let current: CanvasDocument
  let setCurrent: (update: (doc: CanvasDocument) => CanvasDocument) => void
  function Harness() {
    const [doc, setDoc] = useState<CanvasDocument>({ ...emptyCanvasDoc(), ...initialDoc })
    current = doc
    setCurrent = setDoc
    return (
      <UndoDeleteProvider>
        <TabContext.Provider value={activeTab}><CanvasEditor doc={doc} onChange={setDoc} slug={slug} /></TabContext.Provider>
      </UndoDeleteProvider>
    )
  }
  const { container } = render(<Harness />)
  return { container, doc: () => current, changeRemotely: (update: (doc: CanvasDocument) => CanvasDocument) => act(() => setCurrent(update)) }
}

const stroke = (id: string, x: number, y: number): StrokeData => ({ id, points: [[x, y, 0.5], [x + 40, y, 0.5]], color: "#000000", width: 2 })
const note = { id: "note", x: 0, y: 0, width: 200, height: 40, text: "abc", color: "#000000", size: 16 }

const clickButton = (root: Element, label: string) => fireEvent.click(root.querySelector(`button[aria-label="${label}"]`)!)
/** The drawing layer: the canvas's only direct SVG child that is not the decorative dot grid. */
const inkLayer = (root: Element) => root.querySelector('[tabindex="0"] > svg:not([aria-hidden])')!
const at = (clientX: number, clientY: number, init: PointerEventInit = {}) => ({ clientX, clientY, button: 0, buttons: 1, ...init })

/** Releases the pointer over `target`, which only hears of it when no element holds the capture. */
function releaseOver(target: Element, init: PointerEventInit) {
  const pointerId = init.pointerId ?? 1
  fireEvent.pointerUp(capturedBy.get(pointerId) ?? target, { ...init, buttons: 0 })
  capturedBy.delete(pointerId)
}

describe("moving a selection in a nested canvas", () => {
  /** Lassos the nested canvas's stroke and drops it a little further, over `dropOver`'s drawing layer. */
  function moveNestedStroke(dropOver: "nested" | "host") {
    const { container, doc } = renderCanvas({
      attachments: [{ id: "window", kind: "canvas", canvas: { ...emptyCanvasDoc(), strokes: [stroke("s1", 100, 100)] }, x: 0, y: 0, width: 720, height: 480 }],
    })
    const nested = container.querySelector("[data-canvas-attachment]")!
    clickButton(nested, "Select on canvas")
    fireEvent.pointerDown(inkLayer(nested), at(10, 10))
    for (const [x, y] of [[300, 10], [300, 300], [10, 300]] as const) fireEvent.pointerMove(inkLayer(nested), at(x, y))
    fireEvent.pointerUp(inkLayer(nested), at(10, 300))

    document.elementFromPoint = () => inkLayer(dropOver === "nested" ? nested : container)
    fireEvent.pointerDown(nested.querySelector('path[style*="grab"]')!, at(30, 30))
    fireEvent.pointerMove(window, at(35, 35))
    fireEvent.pointerUp(window, at(35, 35))

    const attachment = doc().attachments[0]!
    if (attachment.kind !== "canvas") throw new Error("expected a canvas attachment")
    return { nestedStrokes: attachment.canvas!.strokes, hostStrokes: doc().strokes }
  }

  it("keeps strokes released inside the nested canvas in it", () => {
    const { nestedStrokes, hostStrokes } = moveNestedStroke("nested")
    expect(hostStrokes).toHaveLength(0)
    expect(nestedStrokes.map((s) => s.id)).toEqual(["s1"])
    expect(nestedStrokes[0]!.points[0]![0]).toBeGreaterThan(100)
  })

  it("hands strokes released over the host canvas to it", () => {
    const { nestedStrokes, hostStrokes } = moveNestedStroke("host")
    expect(hostStrokes).toHaveLength(1)
    expect(nestedStrokes).toHaveLength(0)
  })
})

describe("erasing", () => {
  /** An erase begun by pointer 1 beside two strokes; `over` is an event at a canvas position. */
  function beginErase() {
    const { container, doc } = renderCanvas({ strokes: [stroke("first", 100, 100), stroke("second", 100, 300)] })
    // The editor picks its own zoom and pan, so they are read from the layer it draws.
    const [, panX, panY, scale] = /translate\(([^,]+),([^)]+)\) scale\(([^)]+)\)/.exec(inkLayer(container).querySelector("g")!.getAttribute("transform")!)!.map(Number)
    const over = (x: number, y: number, init: PointerEventInit) => at(x * scale! + panX!, y * scale! + panY!, init)
    clickButton(container, "Eraser")
    fireEvent.pointerDown(inkLayer(container), over(500, 500, { pointerId: 1 }))
    return { container, over, ids: () => doc().strokes.map((s) => s.id) }
  }

  it("follows only the pointer that began it", () => {
    const { container, over, ids } = beginErase()
    fireEvent.pointerUp(inkLayer(container), over(500, 500, { pointerId: 2, buttons: 0 }))
    fireEvent.pointerMove(inkLayer(container), over(120, 100, { pointerId: 2 }))
    expect(ids()).toEqual(["first", "second"])

    fireEvent.pointerMove(inkLayer(container), over(120, 100, { pointerId: 1 }))
    expect(ids()).toEqual(["second"])
  })

  it("ends with a release outside the canvas", () => {
    const { container, over, ids } = beginErase()
    releaseOver(container.querySelector('button[aria-label="Undo"]')!, { pointerId: 1 })
    // A press on the toolbar dragged over the canvas
    fireEvent.pointerMove(inkLayer(container), over(120, 100, { pointerId: 1 }))
    expect(ids()).toEqual(["first", "second"])
  })

  it("does not erase on hover when the release got lost", () => {
    const { container, over, ids } = beginErase()
    fireEvent.pointerMove(inkLayer(container), over(120, 100, { pointerId: 1, button: -1, buttons: 0 }))
    expect(ids()).toEqual(["first", "second"])
  })
})

describe("dragging", () => {
  it("follows only the pointer that pressed, until it is cancelled", () => {
    const { container, doc } = renderCanvas({ texts: [note] })
    const dragBand = container.querySelector('div[style*="cursor: grab"]')!
    const x = () => doc().texts[0]!.x
    fireEvent.pointerDown(dragBand, at(0, 0, { pointerId: 1 }))
    fireEvent.pointerMove(window, at(10, 10, { pointerId: 1 }))
    const draggedX = x()

    fireEvent.pointerDown(dragBand, at(400, 700, { pointerId: 2 }))
    fireEvent.pointerMove(window, at(450, 750, { pointerId: 2 }))
    fireEvent.pointerUp(window, at(450, 750, { pointerId: 2 }))
    fireEvent.pointerCancel(window, at(450, 750, { pointerId: 2 }))
    expect(x()).toBe(draggedX)

    fireEvent.pointerMove(window, at(20, 20, { pointerId: 1 }))
    expect(x()).toBeGreaterThan(draggedX)
    const cancelledX = x()

    fireEvent.pointerCancel(window, at(20, 20, { pointerId: 1 }))
    fireEvent.pointerMove(window, at(30, 30, { pointerId: 1 }))
    expect(x()).toBe(cancelledX)
  })
})

describe("undo of one gesture", () => {
  it("takes back all typing in a note, also after a click inside it", () => {
    const { container, doc } = renderCanvas({ texts: [note] })
    fireEvent.click(container.querySelector('[data-testid="note-markdown"]')!)
    const textarea = container.querySelector("textarea")!
    fireEvent.change(textarea, { target: { value: "abc one" } })
    fireEvent.pointerDown(textarea, at(5, 5))
    fireEvent.pointerUp(textarea, at(5, 5, { buttons: 0 }))
    fireEvent.change(textarea, { target: { value: "abc one two" } })
    fireEvent.blur(textarea)

    clickButton(container, "Undo")
    expect(doc().texts[0]!.text).toBe("abc")
  })

  it("splits the typing in a note at an image pasted meanwhile", async () => {
    const { container, doc } = renderCanvas({ texts: [note] }, "project")
    fireEvent.click(container.querySelector('[data-testid="note-markdown"]')!)
    const textarea = container.querySelector("textarea")!
    fireEvent.change(textarea, { target: { value: "abc one" } })
    const image = { type: "image/png", getAsFile: () => new Blob() }
    await act(async () => { fireEvent.paste(textarea, { clipboardData: { items: [image] } }) })
    fireEvent.change(textarea, { target: { value: "abc one two" } })
    fireEvent.blur(textarea)

    clickButton(container, "Undo")
    expect(doc().texts[0]!.text).toBe("abc one")
    expect(doc().frames).toHaveLength(1)
    clickButton(container, "Undo")
    expect(doc().frames).toHaveLength(0)
    clickButton(container, "Undo")
    expect(doc().texts[0]!.text).toBe("abc")
  })

  /** Drags the note while another client applies `remoteChange`. */
  function dragNoteDuring(remoteChange: (doc: CanvasDocument) => CanvasDocument) {
    const canvas = renderCanvas({ texts: [note] })
    fireEvent.pointerDown(canvas.container.querySelector('div[style*="cursor: grab"]')!, at(0, 0))
    fireEvent.pointerMove(window, at(10, 10))
    canvas.changeRemotely(remoteChange)
    fireEvent.pointerMove(window, at(20, 20))
    fireEvent.pointerUp(window, at(20, 20))
    expect(canvas.doc().texts[0]?.x).not.toBe(0)
    return canvas
  }

  it("keeps a stroke another client added during a drag", () => {
    const { container, doc } = dragNoteDuring((current) => ({ ...current, strokes: [...current.strokes, stroke("remote", 300, 300)] }))

    clickButton(container, "Undo")
    expect(doc().texts[0]!.x).toBe(0)
    expect(doc().strokes.map((s) => s.id)).toEqual(["remote"])
    clickButton(container, "Redo")
    expect(doc().texts[0]!.x).toBeGreaterThan(0)
    expect(doc().strokes.map((s) => s.id)).toEqual(["remote"])
  })

  it("keeps the text another client typed into the dragged note", () => {
    const { container, doc } = dragNoteDuring((current) => ({ ...current, texts: current.texts.map((t) => ({ ...t, text: "remote text" })) }))

    clickButton(container, "Undo")
    expect(doc().texts[0]).toMatchObject({ x: 0, y: 0, text: "remote text" })
  })

  it("does not bring back a note another client deleted during the drag", () => {
    const { container, doc } = dragNoteDuring((current) => ({ ...current, texts: [] }))

    clickButton(container, "Undo")
    expect(doc().texts).toHaveLength(0)
  })
})
