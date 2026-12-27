// The live view of an agent's browser over a fake socket.
// @vitest-environment node
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { clientPlatform, configureClient, type ClientPlatform } from "../../setup"
import { openThreadBrowser, type BrowserConnection, type BrowserInput, type BrowserPage, type ThreadBrowserSession } from "../threadBrowser"

vi.mock("../../urls", () => ({ threadBrowserUrl: (threadId: string) => `ws://backend/threads/${threadId}/browser` }))

class FakeSocket {
  static instances: FakeSocket[] = []
  sent: string[] = []
  isOpen = false
  onopen: (() => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  onclose: ((event: { code: number; reason: string }) => void) | null = null

  constructor(readonly url: string) {
    FakeSocket.instances.push(this)
  }

  send(data: string) {
    if (!this.isOpen) throw new Error("send on a socket that is not open")
    this.sent.push(data)
  }

  close() {
    this.isOpen = false
    this.onclose?.({ code: 1000, reason: "" })
  }

  open() {
    this.isOpen = true
    this.onopen?.()
  }

  /** The server closes the socket. */
  drop(code: number, reason = "") {
    this.isOpen = false
    this.onclose?.({ code, reason })
  }

  receive(message: object) { this.onmessage?.({ data: JSON.stringify(message) }) }

  /** What was sent, without the frame rate limits. */
  get messages(): Record<string, unknown>[] { return this.parsed.filter((message) => message.type !== "config") }

  get frameRates(): unknown[] { return this.parsed.filter((message) => message.type === "config").map((message) => message.maxFps) }

  private get parsed(): Record<string, unknown>[] { return this.sent.map((message) => JSON.parse(message)) }
}

const CLICK: BrowserInput = { type: "input_mouse", eventType: "mousePressed", x: 10, y: 20, button: "left", clickCount: 1 }

function frame(seq: number) {
  return { type: "frame", seq, data: "anBlZw==", metadata: { deviceWidth: 1440, deviceHeight: 900, timestamp: 0 } }
}

function status(isHeldByYou: boolean) {
  return { type: "gigachad.status", holder: isHeldByYou ? "human" : "agent", isHeldByYou, isAgentActing: false, lastAgentActionAt: null }
}

const foregroundListeners = new Set<() => void>()
let isAppHidden = false
let configuredPlatform: ClientPlatform

function setAppHidden(isHidden: boolean): void {
  isAppHidden = isHidden
  if (!isHidden) for (const listener of foregroundListeners) listener()
}

const sessions: ThreadBrowserSession[] = []
const connections: BrowserConnection[] = []
const pages: BrowserPage[][] = []

function open(onFrame: () => void | Promise<void> = () => {}): { session: ThreadBrowserSession; socket: FakeSocket } {
  const session = openThreadBrowser("thread-1", { onFrame, onStatus: () => {}, onPages: (open) => pages.push(open), onConnection: (connection) => connections.push(connection) })
  sessions.push(session)
  const socket = FakeSocket.instances.at(-1)!
  socket.open()
  return { session, socket }
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal("WebSocket", FakeSocket)
  isAppHidden = false
  configuredPlatform = clientPlatform()
  configureClient({
    ...configuredPlatform,
    isHidden: () => isAppHidden,
    onForeground(listener) {
      foregroundListeners.add(listener)
      return () => foregroundListeners.delete(listener)
    },
  })
})

afterEach(() => {
  for (const session of sessions.splice(0)) session.close()
  configureClient(configuredPlatform)
  FakeSocket.instances = []
  connections.length = 0
  pages.length = 0
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe("openThreadBrowser", () => {
  it("acks every frame once the listener has drawn it", async () => {
    let finishDrawing = () => {}
    const drawn = new Promise<void>((resolve) => { finishDrawing = resolve })
    const { socket } = open(vi.fn().mockReturnValueOnce(undefined).mockReturnValueOnce(drawn))

    socket.receive(frame(1))
    socket.receive(frame(2))
    await vi.advanceTimersByTimeAsync(0)
    expect(socket.messages).toEqual([{ type: "ack", seq: 1 }])

    finishDrawing()
    await vi.advanceTimersByTimeAsync(0)
    expect(socket.messages).toEqual([{ type: "ack", seq: 1 }, { type: "ack", seq: 2 }])
  })

  it("limits the frame rate on open and again after a reconnect", () => {
    const { socket } = open()
    socket.receive(status(true))
    socket.drop(1012)
    vi.advanceTimersByTime(1000)
    FakeSocket.instances[1]!.open()

    expect(FakeSocket.instances[1]!.frameRates).toEqual([15])
  })

  it("lifts the frame rate limit while this socket holds control", () => {
    const { socket } = open()

    socket.receive(status(true))
    socket.receive(status(true))
    socket.receive(status(false))

    expect(socket.frameRates).toEqual([15, 0, 15])
  })

  it("holds the ack while the app is hidden and sends it once when visible", async () => {
    const { socket } = open()

    setAppHidden(true)
    socket.receive(frame(1))
    await vi.advanceTimersByTimeAsync(0)
    expect(socket.messages).toEqual([])

    setAppHidden(false)
    setAppHidden(false)
    expect(socket.messages).toEqual([{ type: "gigachad.resume" }, { type: "ack", seq: 1 }, { type: "gigachad.resume" }])
  })

  it("drops a held ack with its socket", async () => {
    const { socket } = open()
    setAppHidden(true)
    socket.receive(frame(1))
    await vi.advanceTimersByTimeAsync(0)

    socket.drop(1012)
    vi.advanceTimersByTime(1000)
    FakeSocket.instances[1]!.open()
    setAppHidden(false)

    expect(FakeSocket.instances[1]!.messages).toEqual([{ type: "gigachad.resume" }])
  })

  it("sends input only while the status says this socket holds control", () => {
    const { session, socket } = open()

    session.sendInput(CLICK)
    socket.receive(status(true))
    session.sendInput(CLICK)
    socket.receive(status(false))
    session.sendInput(CLICK)

    expect(socket.messages).toEqual([CLICK])
  })

  it("sends a take and a release as gigachad.control", () => {
    const { session, socket } = open()

    session.setControl(true)
    session.setControl(false)

    expect(socket.messages).toEqual([{ type: "gigachad.control", take: true }, { type: "gigachad.control", take: false }])
  })

  it("asks for a start once, when the socket is open", () => {
    const session = openThreadBrowser("thread-1", { onFrame: () => {}, onStatus: () => {}, onPages: () => {}, onConnection: () => {} })
    sessions.push(session)
    session.start()
    const socket = FakeSocket.instances.at(-1)!
    socket.open()
    expect(socket.messages).toEqual([{ type: "gigachad.start" }])

    socket.drop(1012)
    vi.advanceTimersByTime(1000)
    FakeSocket.instances[1].open()
    expect(FakeSocket.instances[1].messages).toEqual([])
  })

  it("reads the shown page, and gives up when no answer comes or the socket closes", async () => {
    const { session, socket } = open()
    const page = { url: "http://app.test/a", session: { tabs: "[1]" } }

    const answered = session.readPage()
    expect(socket.messages).toEqual([{ type: "gigachad.read_page" }])
    socket.receive({ type: "gigachad.page", page })
    expect(await answered).toEqual(page)

    const unanswered = session.readPage()
    vi.advanceTimersByTime(5000)
    expect(await unanswered).toBeNull()

    const cutOff = session.readPage()
    socket.drop(1012)
    expect(await cutOff).toBeNull()
  })

  it("sends the viewport as gigachad.viewport and again after a reconnect", () => {
    const { session, socket } = open()

    session.setViewport({ width: 960, height: 1700 })
    expect(socket.messages).toEqual([{ type: "gigachad.viewport", width: 960, height: 1700 }])

    socket.drop(1012, "")
    vi.advanceTimersByTime(1000)
    FakeSocket.instances[1].open()
    expect(FakeSocket.instances[1].messages).toEqual([{ type: "gigachad.viewport", width: 960, height: 1700 }])
  })

  it("reconnects after a close with backoff, reporting the reason, and forgets the control it held", () => {
    const { session, socket } = open()
    socket.receive(status(true))

    socket.drop(1011, "agent-browser 0.44.0 is too old")
    expect(connections.at(-1)).toEqual({ state: "reconnecting", closeReason: "agent-browser 0.44.0 is too old" })
    vi.advanceTimersByTime(999)
    expect(FakeSocket.instances).toHaveLength(1)
    vi.advanceTimersByTime(1)
    expect(FakeSocket.instances).toHaveLength(2)

    const second = FakeSocket.instances[1]!
    second.open()
    session.sendInput(CLICK)
    expect(second.messages).toEqual([])
    expect(connections.at(-1)).toEqual({ state: "open", closeReason: null })
  })

  it("stops reconnecting once closed or refused", () => {
    const first = open()
    first.session.close()
    const second = open()
    second.socket.drop(4404, "not your thread")
    vi.advanceTimersByTime(60_000)

    expect(FakeSocket.instances).toHaveLength(2)
    expect(connections.at(-1)).toEqual({ state: "refused", closeReason: "not your thread" })
  })

  it("reports the pages the agent has open", () => {
    const { socket } = open()
    socket.receive({ type: "tabs", tabs: [{ tabId: "t1", title: "Docs", url: "https://a.example/", active: true }, { tabId: "t2", url: "https://b.example/", active: false }, { bad: 1 }] })
    expect(pages).toEqual([[
      { id: "t1", title: "Docs", url: "https://a.example/", isActive: true },
      { id: "t2", title: "", url: "https://b.example/", isActive: false },
    ]])
  })

  it("follows the active page when it navigates without a command of the agent", () => {
    const { socket } = open()
    socket.receive({ type: "tabs", tabs: [{ tabId: "t1", url: "https://a.example/", active: true }, { tabId: "t2", url: "https://b.example/", active: false }] })
    socket.receive({ type: "url", url: "https://a.example/late?id=3" })
    expect(pages.at(-1)!.map((page) => page.url)).toEqual(["https://a.example/late?id=3", "https://b.example/"])
  })
})
