import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { CanvasDocument } from "@/lib/domain/canvasDocument"

const api = vi.hoisted(() => ({
  loadFileViewerText: vi.fn(async () => ""),
  writeRootFile: vi.fn(),
  ApiError: class ApiError extends Error {
    constructor(message: string, readonly status: number) {
      super(message)
    }
  },
}))
const tab = vi.hoisted(() => ({ isActive: true }))

vi.mock("@/contexts/TabContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => tab.isActive,
}))

vi.mock("@/lib/client/api", () => api)
vi.mock("@/hooks/useFollowFiles", () => ({ useFollowFiles: () => {} }))
vi.mock("@/lib/client/streams/changes", () => ({ syncCursorReady: () => Promise.resolve(), subscribeToChanges: () => () => {} }))
// The drawing surface has its own tests; here a click stands for a drawn page.
vi.mock("@/features/editor/canvas/CanvasEditor", () => ({
  CanvasEditor: ({ doc, onChange }: { doc: CanvasDocument; onChange: (next: CanvasDocument) => void }) => (
    <button type="button" onClick={() => onChange({ ...doc, frames: [...doc.frames, { id: `page-${doc.frames.length}`, kind: "page", x: 0, y: 0, width: 794 }] })}>
      draw
    </button>
  ),
}))

import { FileCanvasEditor } from "@/features/editor/canvas/FileCanvasEditor"

const drawAndAutosave = async () => {
  fireEvent.click(screen.getByText("draw"))
  await act(() => vi.advanceTimersByTimeAsync(1000))
}

const CHANGED_ON_DISK = '{"version":1,"frames":[]}'
const pressSave = () => act(async () => { fireEvent.keyDown(document, { key: "s", ctrlKey: true }) })

const openCanvas = async () => {
  const view = render(<FileCanvasEditor path="/repo/board.canvas" slug="proj" onClose={() => {}} />)
  await act(() => vi.advanceTimersByTimeAsync(0))
  return view
}

beforeEach(() => {
  vi.useFakeTimers()
  api.writeRootFile.mockReset()
  api.loadFileViewerText.mockResolvedValue("")
  tab.isActive = true
})
afterEach(() => { vi.useRealTimers() })

it("tells that a canvas on disk could not be saved until a save works", async () => {
  api.writeRootFile.mockRejectedValueOnce(new Error("disk full")).mockResolvedValue(undefined)
  await openCanvas()

  await drawAndAutosave()
  expect(screen.getByRole("alert")).toHaveTextContent("disk full")

  await drawAndAutosave()
  expect(api.writeRootFile).toHaveBeenCalledTimes(2)
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
})

it("replaces a canvas that changed on disk only when the user asks for a save", async () => {
  api.writeRootFile.mockRejectedValueOnce(new api.ApiError("nothing was saved", 409)).mockResolvedValue(undefined)
  const view = await openCanvas()
  api.loadFileViewerText.mockResolvedValue(CHANGED_ON_DISK)

  await drawAndAutosave()
  expect(api.writeRootFile).toHaveBeenLastCalledWith("/repo/board.canvas", expect.any(String), "")
  await drawAndAutosave()
  expect(api.writeRootFile).toHaveBeenCalledTimes(1)
  expect(screen.getByRole("alert")).toHaveTextContent("nothing was saved")

  await pressSave()
  expect(api.writeRootFile).toHaveBeenLastCalledWith("/repo/board.canvas", expect.any(String), CHANGED_ON_DISK)
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  view.unmount()
})

it("writes nothing on closing after a refused save", async () => {
  api.writeRootFile.mockRejectedValueOnce(new api.ApiError("nothing was saved", 409))
  const view = await openCanvas()
  await drawAndAutosave()

  await act(async () => { view.unmount() })
  expect(api.writeRootFile).toHaveBeenCalledTimes(1)
})

it("stores the last stroke when the canvas is closed while a save still runs", async () => {
  let stored = ""
  let finishFirstWrite = () => {}
  const firstWriteHeld = new Promise<void>((resolve) => { finishFirstWrite = resolve })
  api.writeRootFile.mockImplementation(async (_path: string, content: string, base: string) => {
    if (api.writeRootFile.mock.calls.length === 1) await firstWriteHeld
    if (stored !== base && stored !== content) throw new api.ApiError("nothing was saved", 409)
    stored = content
    return content
  })
  const view = await openCanvas()

  await drawAndAutosave()
  fireEvent.click(screen.getByText("draw"))
  await act(async () => { view.unmount() })
  await act(async () => { finishFirstWrite() })

  expect(JSON.parse(stored).frames).toHaveLength(2)
})

it("leaves the save shortcut alone while its tab is hidden", async () => {
  tab.isActive = false
  await openCanvas()
  await pressSave()
  expect(api.writeRootFile).not.toHaveBeenCalled()
})
