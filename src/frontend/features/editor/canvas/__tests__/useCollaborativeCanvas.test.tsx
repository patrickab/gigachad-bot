// Tests of `useCollaborativeCanvas`: sending, retrying, resyncing and closing a canvas's collaboration.
// - The API and the mutation stream are faked; the fake timers drive the send debounce and the retry backoff
import { act, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { CanvasAcceptedBatch, CanvasDocument, CanvasMutation } from "@/lib/domain/canvasDocument"
import { ApiError, type CanvasEndpoint, type ConnectionState } from "@/lib/client"

const api = vi.hoisted(() => ({ loadCanvasSnapshot: vi.fn(), submitCanvasMutations: vi.fn() }))
const stream = vi.hoisted(() => ({ subscribeToCanvasMutationBatches: vi.fn() }))

vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
vi.mock("@/lib/client/streams/canvas", () => stream)

import { useCollaborativeCanvas, type CollaborativeCanvas } from "@/features/editor/canvas/useCollaborativeCanvas"

const KEY = "project/board.canvas"
const SOURCE = `/canvases/${KEY}` as CanvasEndpoint
const EMPTY: CanvasDocument = { version: 1, frames: [], strokes: [], attachments: [], texts: [], shapes: [], connections: [] }
const page = (id: string, x = 0) => ({ id, kind: "page" as const, x, y: 0, width: 794 })

async function flush() {
  // Two ticks drain the awaited snapshot/submit promises chained inside the hook.
  await act(async () => {
    await Promise.resolve()
    await Promise.resolve()
  })
}

describe("useCollaborativeCanvas", () => {
  let deliver: (batch: CanvasAcceptedBatch) => void
  let streamState: (state: ConnectionState) => void
  let resync: () => void

  const sent = (call: number) => api.submitCanvasMutations.mock.calls[call]![1] as CanvasMutation[]
  const batch = (revision: number, mutations: CanvasMutation[]) => act(() => deliver({ canvasKey: KEY, revision, mutations }))

  async function edit(result: { current: CollaborativeCanvas }, frames: CanvasDocument["frames"]) {
    act(() => result.current.replace({ ...result.current.document!, frames }))
    // Advance past the hook's local-edit debounce so the batch is submitted.
    act(() => vi.advanceTimersByTime(75))
    await flush()
  }

  beforeEach(() => {
    vi.useFakeTimers()
    api.loadCanvasSnapshot.mockReset().mockResolvedValue({ revision: 0, document: EMPTY })
    api.submitCanvasMutations.mockReset().mockReturnValue(Promise.withResolvers().promise)
    stream.subscribeToCanvasMutationBatches.mockReset().mockImplementation(
      (_source: CanvasEndpoint, _since: number, onBatch: typeof deliver, onState: typeof streamState, onResync: typeof resync) => {
        deliver = onBatch
        streamState = onState
        resync = onResync
        return vi.fn()
      },
    )
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it("keeps an acknowledged batch visible until the stream delivers it, then sends queued edits", async () => {
    api.submitCanvasMutations.mockResolvedValueOnce({ revision: 1 }).mockResolvedValueOnce({ revision: 2 })
    const { result } = renderHook(() => useCollaborativeCanvas(SOURCE))
    await flush()

    await edit(result, [page("first")])
    await edit(result, [page("first"), page("second")])
    expect(api.submitCanvasMutations).toHaveBeenCalledTimes(1)
    expect(result.current.document!.frames.map((frame) => frame.id)).toEqual(["first", "second"])
    expect(result.current.status).toBe("saving")

    batch(1, sent(0))
    await flush()
    expect(api.submitCanvasMutations).toHaveBeenCalledTimes(2)
    expect(sent(1).map((change) => change.id)).toEqual(["second"])

    batch(2, sent(1))
    expect(result.current.document!.frames.map((frame) => frame.id)).toEqual(["first", "second"])
    expect(result.current.status).toBe("synced")
  })

  describe("closing with edits queued behind a sent batch", () => {
    async function closeWithQueuedEdit(firstAnswer: Promise<{ revision: number }>) {
      api.submitCanvasMutations.mockReturnValueOnce(firstAnswer).mockResolvedValue({ revision: 2 })
      const { result, unmount } = renderHook(() => useCollaborativeCanvas(SOURCE))
      await flush()
      await edit(result, [page("first")])
      await edit(result, [page("first"), page("second")])
      expect(api.submitCanvasMutations).toHaveBeenCalledTimes(1)
      unmount()
    }

    it("sends them once the batch in flight is accepted", async () => {
      const inFlight = Promise.withResolvers<{ revision: number }>()
      await closeWithQueuedEdit(inFlight.promise)
      expect(api.submitCanvasMutations).toHaveBeenCalledTimes(1)

      inFlight.resolve({ revision: 1 })
      await flush()
      expect(api.submitCanvasMutations).toHaveBeenCalledTimes(2)
      expect(sent(1).map((change) => change.id)).toEqual(["second"])
    })

    it("sends them at once when only the stream's confirmation is missing", async () => {
      await closeWithQueuedEdit(Promise.resolve({ revision: 1 }))
      await flush()
      expect(api.submitCanvasMutations).toHaveBeenCalledTimes(2)
      expect(sent(1).map((change) => change.id)).toEqual(["second"])
    })

    it("resends a batch that fails after closing with its original mutation IDs, ahead of them", async () => {
      const inFlight = Promise.withResolvers<{ revision: number }>()
      await closeWithQueuedEdit(inFlight.promise)

      inFlight.reject(new ApiError("server restarting", 503))
      await flush()
      act(() => vi.advanceTimersByTime(250))
      await flush()
      expect(api.submitCanvasMutations).toHaveBeenCalledTimes(2)
      expect(sent(1).map((change) => change.id)).toEqual(["first", "second"])
      expect(sent(1)[0]!.mutationId).toBe(sent(0)[0]!.mutationId)
    })

    it("resends at once when the network returns, and stops listening once all is stored", async () => {
      const { result, unmount } = renderHook(() => useCollaborativeCanvas(SOURCE))
      await flush()
      api.submitCanvasMutations.mockRejectedValue(new TypeError("offline"))
      await edit(result, [page("first")])
      unmount()
      await flush()
      act(() => vi.advanceTimersByTime(20_000))
      await flush()
      api.submitCanvasMutations.mockClear().mockResolvedValue({ revision: 1 })
      window.dispatchEvent(new Event("online"))
      expect(sent(0)).toMatchObject([{ id: "first" }])
      await flush()
      window.dispatchEvent(new Event("online"))
      act(() => vi.advanceTimersByTime(20_000))
      expect(api.submitCanvasMutations).toHaveBeenCalledTimes(1)
    })

    it("keeps trying through a long outage, so a canvas moved to another place loses nothing", async () => {
      const { result, unmount } = renderHook(() => useCollaborativeCanvas(SOURCE))
      await flush()
      api.submitCanvasMutations.mockRejectedValue(new TypeError("network unavailable"))
      await edit(result, [page("first")])
      const outage = async () => { for (let i = 0; i < 12; i++) { act(() => vi.advanceTimersByTime(5_000)); await flush() } }
      await outage()
      unmount()
      await outage()
      api.submitCanvasMutations.mockReset().mockResolvedValue({ revision: 1 })
      act(() => vi.advanceTimersByTime(5_000))
      await flush()
      expect(sent(0).map((change) => change.id)).toEqual(["first"])
    })
  })

  it("reloads the snapshot on a resync, follows from its revision and sends the queued edit", async () => {
    api.submitCanvasMutations.mockResolvedValueOnce({ revision: 1 })
    const { result } = renderHook(() => useCollaborativeCanvas(SOURCE))
    await flush()
    await edit(result, [page("first")])
    await edit(result, [page("first"), page("second")])

    api.loadCanvasSnapshot.mockResolvedValue({ revision: 7, document: { ...EMPTY, frames: [page("first"), page("remote")] } })
    act(() => resync())
    await flush()

    expect(stream.subscribeToCanvasMutationBatches.mock.lastCall![1]).toBe(7)
    expect(sent(1).map((change) => change.id)).toEqual(["second"])
    expect(result.current.document!.frames.map((frame) => frame.id)).toEqual(["first", "remote", "second"])
  })

  it("closes the stream of the earlier of two overlapping reloads", async () => {
    renderHook(() => useCollaborativeCanvas(SOURCE))
    await flush()

    act(() => {
      resync()
      window.dispatchEvent(new Event("online"))
    })
    await flush()

    const [, earlierClose, laterClose] = stream.subscribeToCanvasMutationBatches.mock.results.map((result) => result.value)
    expect(earlierClose).toHaveBeenCalled()
    expect(laterClose).not.toHaveBeenCalled()
  })

  it("rebases pending local edits over remote batches", async () => {
    const { result } = renderHook(() => useCollaborativeCanvas(SOURCE))
    await flush()

    await edit(result, [page("local")])
    batch(1, [{ mutationId: "remote-1", kind: "upsert", entity: "frame", id: "remote", value: page("remote", 900) }])

    expect(result.current.document!.frames.map((frame) => frame.id).sort()).toEqual(["local", "remote"])
  })

  it("does not delete a remote stroke when an edit follows its batch at once", async () => {
    const stroke = (id: string) => ({ id, color: "#000000", size: 4, points: [] })
    const { result } = renderHook(() => useCollaborativeCanvas(SOURCE))
    await flush()

    // One act, so nothing renders between the batch and the edit unless the hook itself does
    act(() => {
      deliver({ canvasKey: KEY, revision: 1, mutations: [
        { mutationId: "remote-1", kind: "upsert", entity: "stroke", id: "remote", value: stroke("remote") },
      ] })
      result.current.replace({ ...result.current.document!, frames: [page("local")] })
    })
    act(() => vi.advanceTimersByTime(75))

    expect(sent(0).map((change) => `${change.kind} ${change.id}`)).toEqual(["upsert local"])
  })

  it("retries a network failure with the original mutation IDs", async () => {
    api.submitCanvasMutations.mockRejectedValueOnce(new TypeError("network unavailable")).mockResolvedValueOnce({ revision: 1 })
    const { result } = renderHook(() => useCollaborativeCanvas(SOURCE))
    await flush()

    await edit(result, [page("first")])
    expect(result.current.status).toBe("error")
    act(() => vi.advanceTimersByTime(250))
    await flush()

    expect(sent(1).map((change) => change.mutationId)).toEqual(sent(0).map((change) => change.mutationId))
    batch(1, sent(1))
    expect(result.current.status).toBe("synced")
  })

  it("does not retry a rejected mutation or a malformed canvas", async () => {
    api.submitCanvasMutations.mockRejectedValueOnce(new ApiError("invalid mutation", 422))
    const { result } = renderHook(() => useCollaborativeCanvas(SOURCE))
    await flush()
    await edit(result, [page("first")])
    act(() => vi.advanceTimersByTime(60_000))
    expect(api.submitCanvasMutations).toHaveBeenCalledTimes(1)
    expect(result.current.status).toBe("error")

    api.loadCanvasSnapshot.mockRejectedValueOnce(new ApiError("Canvas snapshot is not valid JSON", 422))
    const malformed = renderHook(() => useCollaborativeCanvas("/canvases/project/broken.canvas" as CanvasEndpoint))
    await flush()
    act(() => vi.advanceTimersByTime(60_000))
    expect(api.loadCanvasSnapshot).toHaveBeenCalledTimes(2)
    expect(malformed.result.current).toMatchObject({ document: null, status: "error" })
  })

  it("recovers a transient snapshot failure and clears stream errors on reconnect", async () => {
    api.loadCanvasSnapshot.mockRejectedValueOnce(new TypeError("network unavailable"))
    const { result } = renderHook(() => useCollaborativeCanvas(SOURCE))
    await flush()
    expect(result.current).toMatchObject({ document: null, status: "error" })

    act(() => vi.advanceTimersByTime(250))
    await flush()
    expect(result.current.document).toEqual(EMPTY)

    act(() => streamState("reconnecting"))
    expect(result.current.status).toBe("error")
    act(() => streamState("open"))
    expect(result.current.status).toBe("synced")
  })

  it("resends the pending mutations when the stream reopens after offline", async () => {
    api.submitCanvasMutations.mockRejectedValueOnce(new TypeError("network unavailable"))
    const { result } = renderHook(() => useCollaborativeCanvas(SOURCE))
    await flush()
    act(() => result.current.replace({ ...EMPTY, frames: [page("a")] }))
    act(() => vi.advanceTimersByTime(100))
    await flush()
    expect(api.submitCanvasMutations).toHaveBeenCalledTimes(1)

    act(() => streamState("offline"))
    expect(result.current.status).toBe("error")
    act(() => streamState("open"))
    expect(api.submitCanvasMutations).toHaveBeenCalledTimes(2)
  })
})
