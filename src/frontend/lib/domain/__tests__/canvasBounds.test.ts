// @vitest-environment node
// Which strokes and text notes a view of the canvas shows.
import { describe, expect, it } from "vitest"
import { inkAndNotesInView } from "@/lib/domain/canvasBounds"
import { emptyCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"

const view = { minX: 0, minY: 0, maxX: 100, maxY: 100 }
const STROKE_WIDTH = 5

const stroke = (from: [number, number], to: [number, number]): Partial<CanvasDocument> =>
  ({ strokes: [{ id: "ink", points: [from, to], color: "#000000", width: STROKE_WIDTH }] })

const note = (x: number, y: number): Partial<CanvasDocument> =>
  ({ texts: [{ id: "note", x, y, width: 40, height: 20, text: "Note", color: "#000000", size: 16 }] })

describe("inkAndNotesInView", () => {
  it.each([
    { content: "a stroke inside", drawn: stroke([20, 20], [60, 60]), isKept: true },
    { content: "a stroke reaching in", drawn: stroke([-50, 50], [20, 50]), isKept: true },
    { content: "a stroke crossing the whole view", drawn: stroke([-50, 50], [150, 50]), isKept: true },
    { content: "a stroke without points", drawn: { strokes: [{ id: "ink", points: [], color: "#000000", width: STROKE_WIDTH }] }, isKept: false },
    { content: "a stroke whose width alone reaches in from the right", drawn: stroke([103, 20], [103, 60]), isKept: true },
    { content: "a stroke whose width alone reaches in from above", drawn: stroke([20, -3], [60, -3]), isKept: true },
    { content: "a stroke outside", drawn: stroke([110, 20], [110, 60]), isKept: false },
    { content: "a note inside", drawn: note(20, 20), isKept: true },
    { content: "a note reaching in", drawn: note(-30, 90), isKept: true },
    { content: "a note outside to the right", drawn: note(110, 20), isKept: false },
    { content: "a note outside above", drawn: note(20, -30), isKept: false },
  ])("keeps what the view shows any part of: $content", ({ drawn, isKept }) => {
    const document = { ...emptyCanvasDoc(), ...drawn }
    const { strokes, texts } = inkAndNotesInView(document, view)
    expect([...strokes, ...texts]).toEqual(isKept ? [...document.strokes, ...document.texts] : [])
  })
})
