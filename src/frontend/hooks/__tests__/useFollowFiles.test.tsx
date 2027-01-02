// Which followed files and folders are watched on disk, and which changes reach the follower.
import { cleanup, renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { latestSocket, stubFakeSocket, type FakeSocket } from "@/__tests__/fakeSocket"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import type { ChangeEvent } from "@/lib/client"

vi.mock("@/lib/client/urls", () => ({ fileWatchUrl: () => "ws://backend/files/watch" }))

// The sync feed of change events: what a stored key hears.
const feed = vi.hoisted(() => ({ listeners: new Set<(event: ChangeEvent) => void>() }))
vi.mock("@/lib/client/streams/changes", () => ({
  subscribeToChanges: (listener: (event: ChangeEvent) => void) => {
    feed.listeners.add(listener)
    return () => { feed.listeners.delete(listener) }
  },
}))

const SETTLED_MS = 100

/** Let the debounced set update go out and open the socket it created. */
function connect(): FakeSocket {
  vi.advanceTimersByTime(SETTLED_MS)
  const socket = latestSocket()
  socket.open()
  return socket
}

const changed = (path: string): ChangeEvent => ({ seq: 1, resource_kind: "document", resource_key: path, version: null, operation: "write", device_id: "other" })

beforeEach(() => {
  vi.useFakeTimers()
  stubFakeSocket()
})

afterEach(() => {
  cleanup()
  feed.listeners.clear()
  vi.runOnlyPendingTimers()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("useFollowFiles watching", () => {
  it("watches absolute paths only: a stored key is not watched but still hears the sync feed", () => {
    const onChange = vi.fn()
    renderHook(() => useFollowFiles(["project/notes.md", "/abs/a.tex"], onChange, ["project", "/abs/dir"]))
    const socket = connect()
    expect(socket.frames).toEqual([{ type: "watch", files: ["/abs/a.tex"], folders: ["/abs/dir"] }])

    for (const listener of feed.listeners) listener(changed("project/notes.md"))
    for (const listener of feed.listeners) listener(changed("project/chapters/two.md"))
    expect(onChange.mock.calls).toEqual([["project/notes.md"], ["project/chapters/two.md"]])
  })
})

it("does not subscribe to the sync feed without anything to follow", () => {
  renderHook(() => useFollowFiles([], vi.fn()))
  expect(feed.listeners.size).toBe(0)
})

describe("useFollowFiles changes", () => {
  it("reports a change of a followed file and of any file inside a followed folder, nothing else", () => {
    const onChange = vi.fn()
    renderHook(() => useFollowFiles(["/abs/a.tex"], onChange, ["/abs/dir"]))
    const socket = connect()

    socket.receive({ type: "changed", path: "/abs/a.tex" })
    socket.receive({ type: "changed", path: "/abs/dir/deep/b.tex" })
    socket.receive({ type: "changed", path: "/abs/dirx/c.tex" })
    socket.receive({ type: "changed", path: "/abs/other.tex" })

    expect(onChange.mock.calls).toEqual([["/abs/a.tex"], ["/abs/dir/deep/b.tex"]])
  })
})
