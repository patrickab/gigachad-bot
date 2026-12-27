// A thread's browser stream (`WS /api/threads/{thread_id}/browser`, contract session-browser): the agent's Chrome as JPEG
// frames, who holds control of it, and the owner's mouse and keyboard input.
// - One socket per open session; the backend relays it unchanged to genai-host, which relays agent-browser's screencast
// - Every frame is acked (`{type:"ack", seq}`) once the listener has drawn it: agent-browser paces its frames on the acks
// - Unless this socket holds control it asks for at most `WATCHING_MAX_FPS` frames per second
// - While the app is hidden the drawn frame's ack is held, so no further frame comes; it goes out once the app is visible again.
//   Every return sends `gigachad.resume` first: genai-host would otherwise hold the ack itself once the agent has been quiet
// - Input goes out only while the last `gigachad.status` says this socket holds control; otherwise it is dropped here
// - Reconnects with capped backoff until `close()`: an upstream restart (1012) or a browser that cannot start (1011, its
//   reason is reported) is retried; a refusal of the login or thread (1008, 4404) is final
// - Watching starts no browser: `isRunning` says whether one runs, `start()` starts it. Its idle shutdown closes the socket (1012), and
//   the next one waits for the agent or `start()`
// - Its own small reconnect loop rather than `connection.ts`: a browser that fails to start must not mark the whole app offline
import { isHidden, onForeground } from "../setup"
import { threadBrowserUrl } from "../urls"
import { openWebSocket } from "./transports"

export type BrowserHolder = "agent" | "human"

/** Who controls the browser, as genai-host reports it on open and on every change. */
export interface BrowserStatus {
  holder: BrowserHolder
  /** This socket holds control: its input reaches the browser. */
  isHeldByYou: boolean
  /** A `browser` tool call runs an action command right now. */
  isAgentActing: boolean
  /** ISO 8601 time the agent's last action finished; null: none since genai-host started. */
  lastAgentActionAt: string | null
  /** Whether a browser runs; null while genai-host looks. */
  isRunning: boolean | null
}

/** One screencast frame: a base64 JPEG of the page at its device size in CSS pixels. */
export interface BrowserFrame {
  seq: number
  jpegBase64: string
  deviceWidth: number
  deviceHeight: number
}

/** A page the agent has open in its browser; the stream shows the active one. */
export interface BrowserPage {
  id: string
  title: string
  url: string
  isActive: boolean
}

/** The shown page's address and `sessionStorage`: what a copy of it in another browser starts from. */
export interface BrowserPageCopy {
  url: string
  session: Record<string, string>
}

export type MouseButton = "left" | "middle" | "right"

/** Owner input in page coordinates, the shapes agent-browser's stream takes. */
export type BrowserInput =
  | { type: "input_mouse"; eventType: "mousePressed" | "mouseReleased"; x: number; y: number; button: MouseButton; clickCount: number }
  | { type: "input_mouse"; eventType: "mouseMoved"; x: number; y: number; button: "none" }
  | { type: "input_mouse"; eventType: "mouseWheel"; x: number; y: number; deltaX: number; deltaY: number }
  | { type: "input_keyboard"; eventType: "keyDown"; key: string; code: string; text?: string }
  | { type: "input_keyboard"; eventType: "keyUp"; key: string; code: string }

/** `refused`: the backend will not serve this thread's browser to this login; no retry. */
export type BrowserConnectionState = "connecting" | "open" | "reconnecting" | "refused"

export interface BrowserConnection {
  state: BrowserConnectionState
  /** Why the last socket closed, when the server named a reason (e.g. the browser could not start). */
  closeReason: string | null
}

export interface ThreadBrowserListener {
  /** Draw `frame`; it counts as drawn when the returned promise settles, or at once when nothing is returned. */
  onFrame(frame: BrowserFrame): void | Promise<void>
  /** The control status; null while disconnected. */
  onStatus(status: BrowserStatus | null): void
  /** The pages open in the agent's browser, on every change. */
  onPages(pages: BrowserPage[]): void
  onConnection(connection: BrowserConnection): void
}

export interface ThreadBrowserSession {
  /** Send `input`; dropped unless this socket holds control. */
  sendInput(input: BrowserInput): void
  /** Take (`true`) or release (`false`) control; the next status tells whether it held. */
  setControl(take: boolean): void
  /** Ask the host to resize the page viewport (CSS pixels); kept and sent again on every reconnect. */
  setViewport(size: { width: number; height: number }): void
  /** Start the browser when none runs; kept until the socket is open. */
  start(): void
  /** Read the page the agent's browser shows; null when it cannot be read or no answer comes in time. */
  readPage(): Promise<BrowserPageCopy | null>
  /** Close the socket and stop reconnecting. */
  close(): void
}

const WATCHING_MAX_FPS = 15
/** agent-browser's `maxFps` for no limit. */
const UNLIMITED_FPS = 0
const READ_PAGE_LIMIT_MS = 5_000
const INITIAL_BACKOFF_MS = 1_000
const MAX_BACKOFF_MS = 30_000
const POLICY_VIOLATION_CODE = 1008
const THREAD_NOT_FOUND_CODE = 4404
const FINAL_CLOSE_CODES = new Set([POLICY_VIOLATION_CODE, THREAD_NOT_FOUND_CODE])

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null
}

function parseMessage(data: unknown): Record<string, unknown> | null {
  if (typeof data !== "string") return null
  try {
    const message: unknown = JSON.parse(data)
    return isRecord(message) ? message : null
  } catch {
    return null
  }
}

function parseFrame(message: Record<string, unknown>): BrowserFrame | null {
  const { seq, data, metadata } = message
  if (typeof seq !== "number" || typeof data !== "string" || !isRecord(metadata)) return null
  const { deviceWidth, deviceHeight } = metadata
  if (typeof deviceWidth !== "number" || typeof deviceHeight !== "number") return null
  return { seq, jpegBase64: data, deviceWidth, deviceHeight }
}

function parsePages(message: Record<string, unknown>): BrowserPage[] {
  const tabs = Array.isArray(message.tabs) ? message.tabs : []
  return tabs.flatMap((tab: unknown) => {
    if (!isRecord(tab) || typeof tab.tabId !== "string" || typeof tab.url !== "string") return []
    return [{ id: tab.tabId, title: typeof tab.title === "string" ? tab.title : "", url: tab.url, isActive: tab.active === true }]
  })
}

function parseStatus(message: Record<string, unknown>): BrowserStatus | null {
  const { holder, isHeldByYou, isAgentActing, lastAgentActionAt, isRunning } = message
  const isHolder = holder === "agent" || holder === "human"
  const isLastActionTime = lastAgentActionAt === null || typeof lastAgentActionAt === "string"
  if (!isHolder || typeof isHeldByYou !== "boolean" || typeof isAgentActing !== "boolean" || !isLastActionTime) return null
  return { holder, isHeldByYou, isAgentActing, lastAgentActionAt, isRunning: typeof isRunning === "boolean" ? isRunning : null }
}

function parsePageCopy({ page }: Record<string, unknown>): BrowserPageCopy | null {
  if (!isRecord(page) || typeof page.url !== "string" || !isRecord(page.session)) return null
  const entries = Object.entries(page.session).filter((entry): entry is [string, string] => typeof entry[1] === "string")
  return { url: page.url, session: Object.fromEntries(entries) }
}

/** Open `threadId`'s browser stream and keep it open, reconnecting, until `close()`. */
export function openThreadBrowser(threadId: string, listener: ThreadBrowserListener): ThreadBrowserSession {
  let socket: WebSocket | null = null
  let isOpen = false
  let isHeldByYou = false
  let isClosed = false
  let failedAttempts = 0
  let reconnectTimer: ReturnType<typeof setTimeout> | undefined
  let viewport: { width: number; height: number } | null = null
  let isStartDue = false
  /** The drawn frame of the current socket whose ack waits for the app to be visible. */
  let heldAckSeq: number | undefined
  let pages: BrowserPage[] = []
  /** Those waiting for the next `gigachad.page`. */
  let pageReaders: ((page: BrowserPageCopy | null) => void)[] = []

  function answerPageReaders(page: BrowserPageCopy | null): void {
    const readers = pageReaders
    pageReaders = []
    for (const answer of readers) answer(page)
  }

  function sendStart(): void {
    if (!isStartDue || !isOpen) return
    isStartDue = false
    send({ type: "gigachad.start" })
  }

  function sendViewport(): void {
    if (viewport) send({ type: "gigachad.viewport", ...viewport })
  }

  function send(message: object): void {
    if (socket && isOpen) socket.send(JSON.stringify(message))
  }

  function sendFrameRate(): void {
    send({ type: "config", maxFps: isHeldByYou ? UNLIMITED_FPS : WATCHING_MAX_FPS })
  }

  function ackDrawn(current: WebSocket, seq: number): void {
    if (socket !== current) return
    if (isHidden()) heldAckSeq = seq
    else send({ type: "ack", seq })
  }

  function resume(): void {
    if (isHidden()) return
    // Also without a held ack: a frame queued while the phone froze the page is drawn and acked only after this
    send({ type: "gigachad.resume" })
    if (heldAckSeq === undefined) return
    send({ type: "ack", seq: heldAckSeq })
    heldAckSeq = undefined
  }

  function receive(current: WebSocket, data: unknown): void {
    const message = parseMessage(data)
    if (message?.type === "frame") {
      const frame = parseFrame(message)
      if (!frame) return
      const ack = () => ackDrawn(current, frame.seq)
      Promise.resolve(listener.onFrame(frame)).then(ack, ack)
    } else if (message?.type === "gigachad.status") {
      const status = parseStatus(message)
      if (!status) return
      const isControlChanged = status.isHeldByYou !== isHeldByYou
      isHeldByYou = status.isHeldByYou
      if (isControlChanged) sendFrameRate()
      listener.onStatus(status)
    } else if (message?.type === "gigachad.page") {
      answerPageReaders(parsePageCopy(message))
    } else if (message?.type === "tabs") {
      pages = parsePages(message)
      listener.onPages(pages)
    } else if (message?.type === "url" && typeof message.url === "string") {
      // agent-browser sends `tabs` only after its own commands; any other navigation of the active page comes as this alone
      const { url } = message
      pages = pages.map((page) => (page.isActive ? { ...page, url } : page))
      listener.onPages(pages)
    }
  }

  function closed(code: number, reason: string): void {
    socket = null
    isOpen = false
    isHeldByYou = false
    heldAckSeq = undefined
    pages = []
    answerPageReaders(null)
    listener.onStatus(null)
    const closeReason = reason || null
    if (FINAL_CLOSE_CODES.has(code)) {
      isClosed = true
      stopForeground()
      listener.onConnection({ state: "refused", closeReason })
      return
    }
    failedAttempts += 1
    listener.onConnection({ state: "reconnecting", closeReason })
    const delayMs = Math.min(INITIAL_BACKOFF_MS * 2 ** (failedAttempts - 1), MAX_BACKOFF_MS)
    reconnectTimer = setTimeout(connect, delayMs)
  }

  function connect(): void {
    reconnectTimer = undefined
    const current: WebSocket = openWebSocket(threadBrowserUrl(threadId), (data) => {
      if (socket === current) receive(current, data)
    })
    socket = current
    current.onopen = () => {
      if (socket !== current) return
      isOpen = true
      listener.onConnection({ state: "open", closeReason: null })
      // genai-host keeps it until a browser runs, so a later start needs no second one
      sendFrameRate()
      sendViewport()
      sendStart()
    }
    current.onclose = (event) => {
      if (socket !== current) return
      // A socket that opened resets the backoff, one that never did keeps growing it
      if (isOpen) failedAttempts = 0
      closed(event.code, event.reason)
    }
  }

  const stopForeground = onForeground(resume)
  listener.onConnection({ state: "connecting", closeReason: null })
  connect()

  return {
    sendInput(input) {
      if (isHeldByYou) send(input)
    },
    setControl(take) {
      send({ type: "gigachad.control", take })
    },
    setViewport(size) {
      viewport = size
      sendViewport()
    },
    start() {
      isStartDue = true
      sendStart()
    },
    readPage() {
      if (!isOpen) return Promise.resolve(null)
      return new Promise((resolve) => {
        const limit = setTimeout(() => answerPageReaders(null), READ_PAGE_LIMIT_MS)
        pageReaders.push((page) => {
          clearTimeout(limit)
          resolve(page)
        })
        send({ type: "gigachad.read_page" })
      })
    },
    close() {
      if (isClosed) return
      isClosed = true
      answerPageReaders(null)
      stopForeground()
      heldAckSeq = undefined
      clearTimeout(reconnectTimer)
      const closing = socket
      socket = null
      isOpen = false
      closing?.close()
    },
  }
}
