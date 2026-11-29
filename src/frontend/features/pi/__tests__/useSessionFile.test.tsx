import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import { fetchPiSessionEntries, type PiSessionEntries } from "@/lib/backend/api"
import type { HostEvent, SocketObserver } from "../piSocket"
import { useSessionFile } from "../useSessionFile"

vi.mock("@/lib/backend/api", () => ({ fetchPiSessionEntries: vi.fn() }))
const socket = vi.hoisted(() => ({ observers: new Set<SocketObserver>() }))
vi.mock("../piSocket", () => ({
  observePiSocket: (observer: SocketObserver) => {
    socket.observers.add(observer)
    return () => socket.observers.delete(observer)
  },
}))

function entriesOf(question: string): PiSessionEntries {
  return { entries: [{ type: "message", id: "e1", parentId: null, timestamp: "", message: { role: "user", content: question, timestamp: 1 } }], leafId: "e1" }
}

const firstText = (result: { current: ReturnType<typeof useSessionFile> }) => (result.current.transcript?.messages[0] as { content?: unknown } | undefined)?.content
const emit = (event: HostEvent) => act(() => socket.observers.forEach((observer) => observer.onHostEvent?.(event)))

afterEach(() => {
  cleanup()
  vi.mocked(fetchPiSessionEntries).mockReset()
  socket.observers.clear()
})

async function mounted() {
  vi.mocked(fetchPiSessionEntries).mockResolvedValue(entriesOf("first"))
  const hook = renderHook(() => useSessionFile("s1"))
  await waitFor(() => expect(firstText(hook.result)).toBe("first"))
  return hook
}

describe("useSessionFile", () => {
  it.each<[string, () => void, number]>([
    ["names its file", () => emit({ type: "sessions_changed", sessionPaths: ["/s/2026_s1.jsonl"] }), 1],
    ["names no path", () => emit({ type: "sessions_changed", sessionPaths: [] }), 1],
    ["has no paths", () => emit({ type: "sessions_changed" }), 1],
    ["names only another file", () => emit({ type: "sessions_changed", sessionPaths: ["/s/2026_other.jsonl"] }), 0],
    ["is another host event", () => emit({ type: "settings_changed" }), 0],
    ["is the socket opening", () => act(() => socket.observers.forEach((observer) => observer.onOpen?.())), 1],
  ])("reads again when the event %s: %i more", async (_name, fire, moreReads) => {
    await mounted()
    fire()
    await act(async () => {})
    expect(fetchPiSessionEntries).toHaveBeenCalledTimes(1 + moreReads)
  })

  it("reads once more after changes reported during a read, and shows that read", async () => {
    const { result } = await mounted()
    let answer!: (entries: PiSessionEntries) => void
    vi.mocked(fetchPiSessionEntries).mockImplementationOnce(() => new Promise((resolve) => { answer = resolve }))
    emit({ type: "sessions_changed" })
    vi.mocked(fetchPiSessionEntries).mockResolvedValue(entriesOf("last"))
    emit({ type: "sessions_changed" })
    emit({ type: "sessions_changed" })
    await act(async () => answer(entriesOf("middle")))
    await waitFor(() => expect(firstText(result)).toBe("last"))
    expect(fetchPiSessionEntries).toHaveBeenCalledTimes(3)
  })

  it("keeps the transcript when a read fails, and clears the error with the next", async () => {
    const { result } = await mounted()
    vi.mocked(fetchPiSessionEntries).mockRejectedValueOnce(new Error("gone"))
    emit({ type: "sessions_changed" })
    await waitFor(() => expect(result.current.error).toBe("gone"))
    expect(firstText(result)).toBe("first")
    emit({ type: "sessions_changed" })
    await waitFor(() => expect(result.current.error).toBe(""))
  })
})
