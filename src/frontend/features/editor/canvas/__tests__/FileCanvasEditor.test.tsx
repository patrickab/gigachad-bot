import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { CanvasDocument } from "@/lib/domain/canvasDocument"

const api = vi.hoisted(() => ({
  loadFileViewerText: vi.fn(async () => ""),
  writeRootFile: vi.fn(),
  ApiError: class ApiError extends Error {},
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

beforeEach(() => { vi.useFakeTimers() })
afterEach(() => { vi.useRealTimers() })

it("tells that a canvas on disk could not be saved until a save works", async () => {
  api.writeRootFile.mockRejectedValueOnce(new Error("disk full")).mockResolvedValue(undefined)
  render(<FileCanvasEditor path="/repo/board.canvas" slug="proj" onClose={() => {}} />)
  await act(() => vi.advanceTimersByTimeAsync(0))

  await drawAndAutosave()
  expect(screen.getByRole("alert")).toHaveTextContent("disk full")

  await drawAndAutosave()
  expect(api.writeRootFile).toHaveBeenCalledTimes(2)
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
})
