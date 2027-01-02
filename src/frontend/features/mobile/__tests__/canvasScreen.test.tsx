// Tests of the phone viewer's stored canvas: what stays shown while it is reloaded.
// - The API and the mutation stream are faked
import { act, renderHook, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import type { CanvasDocument } from "@/lib/domain/canvasDocument"

const api = vi.hoisted(() => ({ loadCanvasSnapshot: vi.fn() }))
const stream = vi.hoisted(() => ({ subscribeToCanvasMutationBatches: vi.fn() }))

vi.mock("@/lib/client/api", async (importOriginal) => ({ ...await importOriginal<object>(), ...api }))
vi.mock("@/lib/client/streams/canvas", () => stream)

const { useStoredCanvas } = await import("@/features/mobile/canvas/useCanvasDocument")

const BOARD: CanvasDocument = { version: 1, frames: [], strokes: [], attachments: [], texts: [], shapes: [], connections: [] }

describe("useStoredCanvas", () => {
  it("keeps the shown canvas when its reload after a resync fails", async () => {
    let resync = () => {}
    stream.subscribeToCanvasMutationBatches.mockImplementation((...[, , , , onResync]: (() => void)[]) => {
      resync = onResync!
      return () => {}
    })
    api.loadCanvasSnapshot.mockResolvedValueOnce({ revision: 0, document: BOARD }).mockRejectedValue(new Error("server down"))
    const { result } = renderHook(() => useStoredCanvas("project/board.canvas"))
    await waitFor(() => expect(result.current.document).not.toBeNull())

    await act(async () => resync())

    expect(api.loadCanvasSnapshot).toHaveBeenCalledTimes(2)
    expect(result.current.document).toMatchObject(BOARD)
    expect(result.current.error).toBeNull()
  })
})
