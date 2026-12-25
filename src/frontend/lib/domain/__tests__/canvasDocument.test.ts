// Canvas documents: reading them, and the entity changes between two versions and in the undo history.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { A4_WIDTH, diffEntities, historyChanges, emptyCanvasDoc, parseCanvasDoc, restoreHistory, serializeCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"

const item = (id: string, value = 0) => ({ id, value })

describe("parseCanvasDoc", () => {
  it.each([
    ["current", { frames: [] }],
    ["legacy", { pages: [], imageEmbeds: [], pdfEmbeds: [] }],
  ])("keeps unknown top-level fields of a %s canvas through a save, without the legacy collections", (_shape, collections) => {
    const stored = JSON.stringify({ version: 1, ...collections, background: { grid: "dots" } })
    const saved = JSON.parse(serializeCanvasDoc(parseCanvasDoc(stored)))
    expect(saved).toEqual({ ...emptyCanvasDoc(), background: { grid: "dots" } })
  })

  it("keeps the pages, images and PDFs of a legacy canvas as frames and attachments", () => {
    const stored = JSON.stringify({
      version: 1,
      pages: [{ id: "page", x: 1, y: 2 }],
      imageEmbeds: [{ id: "image", path: "images/a.png", x: 10, y: 20, width: 320 }],
      pdfEmbeds: [{ id: "pdf", path: "files/a.pdf", x: 30, y: 40, width: 500 }],
    })
    expect(parseCanvasDoc(stored)).toEqual({
      ...emptyCanvasDoc(),
      frames: [
        { id: "page", kind: "page", x: 1, y: 2, width: A4_WIDTH },
        { id: "image", kind: "image", path: "images/a.png", x: 10, y: 20, width: 320 },
      ],
      attachments: [{ id: "pdf", kind: "pdf", path: "files/a.pdf", x: 30, y: 40, width: 500 }],
    })
  })
})

describe("parseCanvasDoc on text that is no canvas", () => {
  it.each(["", " \n"])("reads blank text %j as a new canvas", (text) => {
    expect(parseCanvasDoc(text)).toEqual(emptyCanvasDoc())
  })

  it.each([
    ["cut off JSON", '{"version":1,"frames":['],
    ["an unknown version", '{"version":2,"frames":[]}'],
    ["no version", '{"frames":[]}'],
    ["no object", "null"],
    ["a list", "[]"],
    ["frames that are no list", '{"version":1,"frames":{"a":{}}}'],
    ["strokes that are no objects", '{"version":1,"frames":[],"strokes":[1]}'],
    ["legacy pages that are no list", '{"version":1,"pages":"none"}'],
    ["a nested canvas with broken frames", '{"version":1,"frames":[],"attachments":[{"id":"n","kind":"canvas","canvas":{"version":1,"frames":"none"}}]}'],
  ])("refuses %s", (_case, text) => {
    expect(() => parseCanvasDoc(text)).toThrow(/canvas/)
  })
})

describe("diffEntities", () => {
  it("emits upserts and new entities in `after` order, then deletions in `before` order", () => {
    const before = [item("a"), item("b"), item("c"), item("d")]
    const after = [item("n1"), item("a"), item("c", 1), item("n2")]
    expect(diffEntities(before, after).map((change) => [change.id, change.before?.id ?? null, change.after?.id ?? null])).toEqual([
      ["n1", null, "n1"],
      ["c", "c", "c"],
      ["n2", null, "n2"],
      ["b", "b", null],
      ["d", "d", null],
    ])
  })

  it("skips unchanged references and entities the comparator calls equal", () => {
    const a = item("a")
    expect(diffEntities([a, item("b", 1)], [a, item("b", 2)], (x, y) => x.id === y.id)).toEqual([])
  })
})

describe("historyChanges", () => {
  it("ignores an attachment's page, which is navigation rather than an edit", () => {
    const attachment = { id: "pdf", kind: "pdf" as const, path: "a.pdf", x: 0, y: 0, width: 500 }
    const before = { ...emptyCanvasDoc(), attachments: [attachment] }
    const after = { ...emptyCanvasDoc(), attachments: [{ ...attachment, page: 3 }] }
    expect(historyChanges(before, after)).toEqual([])
  })
})

describe("restoreHistory", () => {
  const drawn: CanvasDocument = { ...emptyCanvasDoc(), strokes: [{ id: "s", points: [[1, 2, 0.5]], color: "#000", width: 2 }] } as CanvasDocument
  const changes = historyChanges(emptyCanvasDoc(), drawn)

  it("undoes a stroke the server sent back with its keys in another order", () => {
    const echoed = { ...drawn, strokes: [{ id: "s", color: "#000", width: 2, points: [[1, 2, 0.5]] }] } as CanvasDocument
    expect(restoreHistory(echoed, changes, "undo").strokes).toEqual([])
  })

  it("undoes a stroke whose -0 coordinate the server sent back as 0", () => {
    const stroke = (x: number) => ({ ...emptyCanvasDoc(), strokes: [{ id: "s", color: "#000", width: 2, points: [[x, 2, 0.5]] }] }) as CanvasDocument
    expect(restoreHistory(stroke(0), historyChanges(emptyCanvasDoc(), stroke(-0)), "undo").strokes).toEqual([])
  })

  it("leaves a stroke alone that was edited since", () => {
    const edited = { ...drawn, strokes: [{ id: "s", color: "#f00", width: 2, points: [[1, 2, 0.5]] }] } as CanvasDocument
    expect(restoreHistory(edited, changes, "undo")).toBe(edited)
  })
})
