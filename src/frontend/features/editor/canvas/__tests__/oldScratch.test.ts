import { beforeEach, expect, it, vi } from "vitest"
import { emptyCanvasDoc, serializeCanvasDoc } from "@/lib/domain/canvasDocument"
import { storeOldScratch } from "../oldScratch"

const createDocument = vi.hoisted(() => vi.fn())
vi.mock("@/lib/client", () => ({ createDocument }))

const stored = new Map<string, string>()
vi.stubGlobal("localStorage", {
  getItem: (key: string) => stored.get(key) ?? null,
  setItem: (key: string, value: string) => { stored.set(key, value) },
  removeItem: (key: string) => { stored.delete(key) },
})

const KEY = "scratch-canvas-doc"
const drawn = serializeCanvasDoc({ ...emptyCanvasDoc(), texts: [{ id: "n1", x: 0, y: 0, w: 100, text: "keep me" }] } as never)

beforeEach(() => { stored.clear(); createDocument.mockReset().mockResolvedValue({ path: "note/x.canvas" }) })

it("stores the drawing as a canvas and then clears it", async () => {
  localStorage.setItem(KEY, drawn)
  await storeOldScratch()
  expect(createDocument).toHaveBeenCalledWith("", expect.stringMatching(/^Scratch \d{4}-\d\d-\d\d\.canvas$/), drawn)
  expect(localStorage.getItem(KEY)).toBeNull()
})

it("keeps the drawing when the server does not store it", async () => {
  createDocument.mockRejectedValue(new Error("offline"))
  localStorage.setItem(KEY, drawn)
  await storeOldScratch()
  expect(localStorage.getItem(KEY)).toBe(drawn)
})

it("keeps a drawing of the earliest shape and does not store it", async () => {
  const oldShape = JSON.stringify({ version: 1, pages: [{ id: "p", x: 0, y: 0 }], imageEmbeds: [], pdfEmbeds: [], strokes: [], texts: [] })
  localStorage.setItem(KEY, oldShape)
  await storeOldScratch()
  expect(createDocument).not.toHaveBeenCalled()
  expect(localStorage.getItem(KEY)).toBe(oldShape)
})

it("keeps a text it cannot read and stores nothing for an empty canvas", async () => {
  localStorage.setItem(KEY, "{broken")
  await storeOldScratch()
  expect(localStorage.getItem(KEY)).toBe("{broken")
  localStorage.setItem(KEY, serializeCanvasDoc(emptyCanvasDoc()))
  await storeOldScratch()
  expect(createDocument).not.toHaveBeenCalled()
  expect(localStorage.getItem(KEY)).toBeNull()
})
