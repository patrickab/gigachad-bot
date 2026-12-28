// The file watch over a fake socket: which files and folders it registers, the changes it announces, and its reconnect.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { onFileChange } from "../../state/fileEvents"
import { connectionState } from "../connection"
import { watchCheckouts, watchFiles, type WatchTargets } from "../fileWatch"

vi.mock("../../urls", () => ({ fileWatchUrl: () => "ws://backend/files/watch" }))
vi.mock("../changes", () => ({ subscribeToChanges: () => () => {} }))

// What happened in order: the watch frames the sockets sent and the paths the listeners heard.
const timeline: string[] = []

class FakeSocket {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static readonly CLOSED = 3
  static instances: FakeSocket[] = []
  readyState = FakeSocket.CONNECTING
  closedByClient = false
  sent: string[] = []
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onclose: (() => void) | null = null

  constructor(readonly url: string) {
    FakeSocket.instances.push(this)
  }

  send(data: string) {
    if (this.readyState !== FakeSocket.OPEN) throw new Error("send on a socket that is not open")
    this.sent.push(data)
    timeline.push("watch frame")
  }

  close() {
    this.closedByClient = true
    this.readyState = FakeSocket.CLOSED
    this.onclose?.()
  }

  open() {
    this.readyState = FakeSocket.OPEN
    this.onopen?.()
  }

  /** The connection breaks under the client. */
  drop() {
    this.readyState = FakeSocket.CLOSED
    this.onclose?.()
  }

  receive(message: object) { this.onmessage?.({ data: JSON.stringify(message) }) }

  receiveRaw(data: unknown) { this.onmessage?.({ data }) }

  get frames(): Record<string, unknown>[] { return this.sent.map((frame) => JSON.parse(frame)) }
}

const SETTLED_MS = 100
const cleanups: Array<() => void> = []

/** Register `targets` like an editor does, and release it after the test. */
function follow({ files = [], folders = [] }: Partial<WatchTargets>): () => void {
  const release = watchFiles({ files, folders })
  cleanups.push(release)
  return release
}

/** Listen to file changes like an editor does, and stop after the test. */
function listen(match: string | ((path: string) => boolean), listener: (path: string) => void): void {
  cleanups.push(onFileChange(match, listener))
}

/** Let the debounced set update go out and open the socket it created. */
function connect(): FakeSocket {
  vi.advanceTimersByTime(SETTLED_MS)
  const socket = FakeSocket.instances.at(-1)!
  socket.open()
  return socket
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal("WebSocket", FakeSocket)
  // The platform's online and focus signals listen on both, the only DOM a stream needs
  vi.stubGlobal("window", new EventTarget())
  vi.stubGlobal("document", new EventTarget())
})

afterEach(() => {
  for (const cleanup of cleanups.splice(0)) cleanup()
  vi.runOnlyPendingTimers()
  FakeSocket.instances = []
  timeline.length = 0
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("watchFiles registrations", () => {
  it("sends a path held by two registrations once and unwatches it only after both left", () => {
    const first = follow({ files: ["/a.tex"] })
    const second = follow({ files: ["/a.tex", "/b.tex"], folders: ["/proj"] })
    follow({ files: ["/c.tex"] })
    const socket = connect()
    expect(socket.frames).toEqual([{ type: "watch", files: ["/a.tex", "/b.tex", "/c.tex"], folders: ["/proj"] }])

    first()
    vi.advanceTimersByTime(SETTLED_MS)
    expect(socket.frames).toHaveLength(1)

    second()
    vi.advanceTimersByTime(SETTLED_MS)
    expect(socket.frames.at(-1)).toEqual({ type: "watch", files: ["/c.tex"], folders: [] })
  })
})

describe("watchFiles changes", () => {
  it("reports a changed file to every onFileChange listener, a folder's inner file included", () => {
    const heard = vi.fn()
    const exact = vi.fn()
    listen(() => true, heard)
    listen("/a.tex", exact)
    follow({ files: ["/a.tex"], folders: ["/proj"] })
    const socket = connect()

    socket.receive({ type: "changed", path: "/a.tex" })
    socket.receive({ type: "changed", path: "/proj/chapters/intro.tex" })

    expect(heard.mock.calls).toEqual([["/a.tex"], ["/proj/chapters/intro.tex"]])
    expect(exact.mock.calls).toEqual([["/a.tex"]])
  })

  it("ignores frames that are not a change of a path", () => {
    const reported = vi.spyOn(console, "error").mockImplementation(() => {})
    const heard = vi.fn()
    listen(() => true, heard)
    follow({ files: ["/a.tex"] })
    const socket = connect()

    socket.receive({ type: "refused", path: "/a.tex", message: "outside the roots" })
    socket.receive({ type: "changed" })
    socket.receive({ type: "changed", path: 7 })
    socket.receiveRaw("not json")
    socket.receiveRaw(new ArrayBuffer(4))

    expect(heard).not.toHaveBeenCalled()
    reported.mockRestore()
  })
})

describe("watchFiles reconnect", () => {
  it("re-sends the set, with what was registered meanwhile, and reports every watched path once after the frame; the first open reports none", () => {
    listen(() => true, (path) => timeline.push(`changed ${path}`))
    follow({ files: ["/a.tex", "/b.tex"], folders: ["/proj"] })
    const first = connect()
    expect(timeline).toEqual(["watch frame"])
    expect(connectionState()).toBe("open")

    first.drop()
    expect(connectionState()).toBe("reconnecting")
    follow({ files: ["/c.tex"] })
    vi.advanceTimersByTime(499)
    expect(FakeSocket.instances).toHaveLength(1)
    vi.advanceTimersByTime(1)
    expect(FakeSocket.instances).toHaveLength(2)

    const second = FakeSocket.instances[1]!
    second.open()
    expect(second.frames).toEqual([{ type: "watch", files: ["/a.tex", "/b.tex", "/c.tex"], folders: ["/proj"] }])
    expect(timeline).toEqual(["watch frame", "watch frame", "changed /a.tex", "changed /b.tex", "changed /c.tex", "changed /proj"])

    vi.advanceTimersByTime(SETTLED_MS)
    expect(second.frames).toHaveLength(1)
    expect(timeline).toHaveLength(6)
  })

  it("does not reconnect when the last registration left during the outage", () => {
    const release = follow({ files: ["/a.tex"] })
    const socket = connect()

    socket.drop()
    release()
    vi.advanceTimersByTime(60_000)

    expect(FakeSocket.instances).toHaveLength(1)
  })
})

describe("watchCheckouts", () => {
  it("tells only the listeners of a changed checkout, no file listener, and all of them after a reconnect", () => {
    const [marks, tree, other, file] = [vi.fn(), vi.fn(), vi.fn(), vi.fn()]
    listen(() => true, file)
    const leave = watchCheckouts(["/repo"], marks)
    cleanups.push(watchCheckouts(["/repo"], tree), watchCheckouts(["/other"], other))
    const socket = connect()
    expect(socket.frames).toEqual([{ type: "watch", files: [], folders: [], checkouts: ["/other", "/repo"] }])

    socket.receive({ type: "checkout_changed", path: "/repo" })
    expect([marks, tree, other, file].map((heard) => heard.mock.calls.length)).toEqual([1, 1, 0, 0])

    leave()
    socket.drop()
    vi.runOnlyPendingTimers()
    FakeSocket.instances.at(-1)!.open()
    expect([marks, tree, other, file].map((heard) => heard.mock.calls.length)).toEqual([1, 2, 1, 0])
  })

  it("tells of a further save only the registrations with `onSaved`", () => {
    const [sidebar, view, saved, file] = [vi.fn(), vi.fn(), vi.fn(), vi.fn()]
    listen(() => true, file)
    cleanups.push(watchCheckouts(["/repo"], sidebar), watchCheckouts(["/repo"], view, { onSaved: saved }))

    connect().receive({ type: "checkout_saved", path: "/repo" })

    expect(saved.mock.calls).toEqual([["/repo"]])
    expect([sidebar, view, file].map((heard) => heard.mock.calls.length)).toEqual([0, 0, 0])
  })

  it("tells present and later registrations of an unwatched checkout, and forgets it on a reconnect", () => {
    const [present, later, afterReconnect] = [vi.fn(), vi.fn(), vi.fn()]
    const follow = (onUnwatched: (path: string) => void) => cleanups.push(watchCheckouts(["/huge"], () => {}, { onUnwatched }))
    follow(present)
    const socket = connect()
    socket.receive({ type: "checkout_unwatched", path: "/huge" })
    expect(present.mock.calls).toEqual([["/huge"]])

    follow(later)
    expect(later.mock.calls).toEqual([["/huge"]])
    expect(present).toHaveBeenCalledTimes(1)

    socket.drop()
    vi.runOnlyPendingTimers()
    FakeSocket.instances.at(-1)!.open()
    follow(afterReconnect)
    expect(afterReconnect).not.toHaveBeenCalled()
  })

  it("forgets an unwatched checkout that left the watch set, since the server looks at it anew", () => {
    const returning = vi.fn()
    cleanups.push(watchCheckouts(["/repo"], () => {}))
    const leave = watchCheckouts(["/huge"], () => {})
    connect().receive({ type: "checkout_unwatched", path: "/huge" })
    leave()
    vi.advanceTimersByTime(SETTLED_MS)

    cleanups.push(watchCheckouts(["/huge"], () => {}, { onUnwatched: returning }))
    expect(returning).not.toHaveBeenCalled()
  })
})
