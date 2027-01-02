// A canvas file on disk in its editor: autosave, refused and failed saves, and the drawing kept in the browser meanwhile.
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { ApiError } from "@/lib/client"
import type { CanvasDocument } from "@/lib/domain/canvasDocument"

const api = vi.hoisted(() => ({
  loadFileViewerText: vi.fn(async () => ""),
  writeRootFile: vi.fn(),
}))
const tab = vi.hoisted(() => ({ isActive: true }))

vi.mock("@/contexts/TabContext", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/contexts/TabContext")>(), useTabActive: () => tab.isActive,
}))

vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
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

const keptCopies = () => Array.from({ length: localStorage.length }, (_, index) => localStorage.getItem(localStorage.key(index)!))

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
  api.writeRootFile.mockRejectedValueOnce(new ApiError("nothing was saved", 409)).mockResolvedValue(undefined)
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

it("brings back a canvas that is gone only when the user saves again", async () => {
  api.loadFileViewerText.mockResolvedValue(CHANGED_ON_DISK)
  api.writeRootFile.mockImplementation(async (_path: string, _content: string, base: string) => {
    if (base !== "") throw new ApiError("gone", 409, "file_gone")
  })
  const view = await openCanvas()
  await drawAndAutosave()
  await drawAndAutosave()
  expect(api.writeRootFile).toHaveBeenCalledTimes(1)
  expect(screen.getByRole("alert")).toHaveTextContent("gone")

  await pressSave()
  expect(screen.getByRole("alert")).toHaveTextContent("Save again")
  await pressSave()
  expect(api.writeRootFile).toHaveBeenLastCalledWith("/repo/board.canvas", expect.any(String), "")
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  view.unmount()
})

it("writes nothing on closing after a refused save", async () => {
  api.writeRootFile.mockRejectedValueOnce(new ApiError("nothing was saved", 409))
  const view = await openCanvas()
  await drawAndAutosave()

  await act(async () => { view.unmount() })
  expect(api.writeRootFile).toHaveBeenCalledTimes(1)
})

it("stores the last stroke when the canvas is closed while a save still runs", async () => {
  let stored = ""
  const firstWrite = Promise.withResolvers<void>()
  api.writeRootFile.mockImplementation(async (_path: string, content: string, base: string) => {
    if (api.writeRootFile.mock.calls.length === 1) await firstWrite.promise
    if (stored !== base && stored !== content) throw new ApiError("nothing was saved", 409)
    stored = content
    return content
  })
  const view = await openCanvas()

  await drawAndAutosave()
  fireEvent.click(screen.getByText("draw"))
  await act(async () => { view.unmount() })
  await act(async () => { firstWrite.resolve() })

  expect(JSON.parse(stored).frames).toHaveLength(2)
})

/** A file that, like the backend, refuses text made from another version than the one it holds. */
const fileOnDisk = (text: string) => {
  const file = { text }
  api.loadFileViewerText.mockImplementation(async () => file.text)
  api.writeRootFile.mockImplementation(async (_path: string, content: string, base: string) => {
    if (file.text !== base && file.text !== content) throw new ApiError("nothing was saved", 409)
    file.text = content
    return content
  })
  return file
}
const storedFrames = (text: string) => JSON.parse(text).frames
const close = (view: { unmount: () => void }) => act(async () => { view.unmount() })

it("restores a drawing whose save on closing failed and stores it over the text it was made from", async () => {
  const file = fileOnDisk(CHANGED_ON_DISK)
  api.writeRootFile.mockRejectedValueOnce(new Error("disk full"))
  const view = await openCanvas()
  fireEvent.click(screen.getByText("draw"))
  await close(view)

  await openCanvas()
  expect(screen.getByRole("alert")).toHaveTextContent("had not been saved")
  await act(() => vi.advanceTimersByTimeAsync(1000))

  expect(storedFrames(file.text)).toHaveLength(1)
})

it("restores a refused drawing without overwriting the newer file", async () => {
  const file = fileOnDisk("")
  const view = await openCanvas()
  file.text = CHANGED_ON_DISK
  await drawAndAutosave()
  fireEvent.click(screen.getByText("draw"))
  await close(view)

  await openCanvas()
  await act(() => vi.advanceTimersByTimeAsync(1000))

  expect(file.text).toBe(CHANGED_ON_DISK)
  expect(screen.getByRole("alert")).toHaveTextContent("nothing was saved")
  await pressSave()
  expect(storedFrames(file.text)).toHaveLength(2)
})

it("restores nothing after a successful save", async () => {
  const file = fileOnDisk("")
  api.writeRootFile.mockRejectedValueOnce(new Error("disk full"))
  const view = await openCanvas()
  await drawAndAutosave()
  await drawAndAutosave()
  await close(view)
  file.text = CHANGED_ON_DISK

  await openCanvas()

  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
})

it("keeps the drawing another window kept when this one saves", async () => {
  api.writeRootFile.mockRejectedValueOnce(new ApiError("nothing was saved", 409)).mockResolvedValue(undefined)
  await openCanvas()
  await openCanvas()
  const [refused, saving] = screen.getAllByText("draw")
  fireEvent.click(refused)
  await act(() => vi.advanceTimersByTimeAsync(1000))
  const kept = keptCopies()

  fireEvent.click(saving)
  await act(() => vi.advanceTimersByTimeAsync(1000))

  expect(api.writeRootFile).toHaveBeenCalledTimes(2)
  expect(keptCopies()).toEqual(kept)
})

it("leaves the save shortcut alone while its tab is hidden", async () => {
  tab.isActive = false
  await openCanvas()
  await pressSave()
  expect(api.writeRootFile).not.toHaveBeenCalled()
})
