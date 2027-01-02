// What saving a canvas reaches: the editors in its windows, also in those of a canvas inside it.
import { useState } from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { UndoDeleteProvider } from "@/contexts/UndoDeleteContext"
import { emptyCanvasDoc, type CanvasAttachment, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { CollaborativeCanvasEditor } from "../canvas/CanvasEditor"
import { saveIfOpen, saveOpenDocument, useSavesOnMove } from "../openDocuments"

const OUTER = "note/outer.canvas"
const INNER = "note/inner.canvas"
const NEAR = "graph/near/a.c4"
const DEEP = "graph/deep/a.c4"

const place = { x: 0, y: 0, width: 400, height: 300, title: "" }
const architecture = (path: string): CanvasAttachment => ({ ...place, id: path, kind: "architecture-graph", path })
const windowsOf: Record<string, CanvasAttachment[]> = {
  [OUTER]: [architecture(NEAR), { ...place, id: "inner", kind: "canvas", path: INNER }],
  [INNER]: [architecture(DEEP)],
}

vi.mock("@/lib/client", async (original) => ({ ...await original<object>(), canvasEndpoint: (path: string) => path }))
vi.mock("@/lib/client/streams/changes", () => ({ syncCursorReady: () => Promise.resolve(), subscribeToChanges: () => () => {} }))
vi.mock("../canvas/useCollaborativeCanvas", () => ({
  useCollaborativeCanvas: (endpoint: unknown) => {
    const [document, replace] = useState<CanvasDocument>(() => ({ ...emptyCanvasDoc(), attachments: windowsOf[String(endpoint)] }))
    return { document, replace, status: "ready", retry: () => {} }
  },
}))

const save = vi.fn<(path: string) => Promise<boolean>>()
// A window in text mode: its editor knows only its own path
vi.mock("../architecture/LazyArchitectureWindow", () => ({
  LazyArchitectureWindow: function Editor({ path }: { path: string }) {
    useSavesOnMove(path, () => save(path))
    return <output>{path}</output>
  },
}))

beforeEach(() => {
  save.mockReset().mockResolvedValue(true)
  render(<UndoDeleteProvider><CollaborativeCanvasEditor endpoint={OUTER as never} docPath={OUTER} /></UndoDeleteProvider>)
})

const savedPaths = () => save.mock.calls.map(([path]) => path).sort()

it.each([
  ["every editor on it, two levels deep", OUTER, [DEEP, NEAR]],
  ["only those of the inner canvas", INNER, [DEEP]],
])("saving a canvas saves %s", async (_case, path, expected) => {
  expect(await saveOpenDocument(path)).toBe(true)
  expect(savedPaths()).toEqual(expected)
})

it("answers false when an editor two levels deep could not save", async () => {
  save.mockImplementation(async (path) => path !== DEEP)
  expect(await saveOpenDocument(OUTER)).toBe(false)
  expect(await saveOpenDocument(NEAR)).toBe(true)
})

it("has nothing to wait for without an open editor", async () => {
  expect(saveIfOpen("note/other.canvas")).toBeNull()
  expect(await saveOpenDocument("note/other.canvas")).toBe(true)
})

it("removes a canvas window only once the editors in it are saved", async () => {
  const removeInner = () => act(async () => { fireEvent.click(screen.getAllByRole("button", { name: "Remove attachment" })[1]) })
  save.mockResolvedValue(false)
  await removeInner()
  expect(savedPaths()).toEqual([DEEP])
  expect(screen.getByText(DEEP)).toBeInTheDocument()

  save.mockResolvedValue(true)
  await removeInner()
  expect(screen.queryByText(DEEP)).toBeNull()
  expect(screen.getByText(NEAR)).toBeInTheDocument()
})
