// One backend Neovim session over its socket: takes commands from the start, answers saves and pastes, reports what happens in Neovim.
import { isFileGone, offeringToWriteAnew } from "@/hooks/useRootFileDocument"
import { neovimSessionUrl } from "@/lib/client"
import { errorMessage } from "@/lib/utils"
import { WAITS_FOR_OPEN, type NeovimCommand, type NeovimEvent, type NeovimReport, type NeovimSessionFrame } from "./neovimProtocol"

export interface TerminalSize { rows: number; cols: number }

/** A save under way, settled with why it failed or null. */
interface Write { path: string; settle: (error: string | null) => void }

type OpenFrame = Extract<NeovimSessionFrame, { type: "open" }>

export interface NeovimSessionHandlers {
  /** Terminal output, to be drawn. */
  output: (bytes: Uint8Array) => void
  /** Store a `:w` of `path`. `base` is the stored text `text` was made from. Resolves to the text now stored. */
  save: (text: string, path: string, base: string) => Promise<string>
  /** What a paste into `path` inserts. */
  readClipboard: (path: string) => Promise<string>
  yanked: (text: string) => void
  /** `text` is null once the buffer of `path` agrees with its file again. */
  unsavedChanged: (path: string, text: string | null) => void
  /** Esc in normal mode. */
  left: () => void
  appEvent: (event: NeovimEvent) => void
  /** The session is over without `close`. `exitCode` is null when the connection broke. */
  ended: (exitCode: number | null, closeCode: number) => void
}

export interface NeovimSession {
  /** Open the socket. Neovim starts with `open`, which can come later. */
  connect: (handlers: NeovimSessionHandlers) => void
  /** Start Neovim, once the socket is there. `openFrame` is read then. */
  open: (openFrame: () => OpenFrame) => void
  isOpen: () => boolean
  /** False when the command was not taken. */
  send: (command: NeovimCommand) => boolean
  sendInput: (bytes: Uint8Array<ArrayBuffer>) => void
  resize: (size: TerminalSize) => void
  setBackground: (isLight: boolean) => void
  /** Save the buffer of `path` for the app, not for the user: unlike a repeated `:w` it never brings back a file that is gone. Rejects with the reason when the text was not stored. A session that is not open has nothing to save. */
  saveUnsaved: (path: string) => Promise<void>
  /** End the session. Unsaved edits and waiting commands are discarded. */
  close: () => void
}

/** A session that is being opened: commands that may wait are sent in order once it is open, and never reach another session. */
export function createNeovimSession(): NeovimSession {
  let socket: WebSocket | null = null
  let isClosed = false
  let requestedOpen: (() => OpenFrame) | null = null
  let isOpenSent = false
  // Null once the session is open or over
  let waiting: NeovimCommand[] | null = []
  let sentSize: TerminalSize | null = null
  let isBackgroundLight: boolean | null = null
  const writes = new Set<Write>()
  // Files whose last `:w` was refused because they are gone: the next one writes them anew
  const toldGone = new Set<string>()

  const isConnected = () => socket?.readyState === WebSocket.OPEN
  const isOpen = () => isOpenSent && isConnected()
  const sendFrame = (frame: NeovimCommand | NeovimSessionFrame) => { if (isOpen()) socket?.send(JSON.stringify(frame)) }

  const send = (command: NeovimCommand) => {
    if (isOpen()) {
      sendFrame(command)
      return true
    }
    if (waiting === null || !WAITS_FOR_OPEN.has(command.type)) return false
    const last = waiting.at(-1)
    const isNewerText = command.type === "set_content" && last?.type === "set_content" && last.path === command.path
    if (isNewerText) waiting.pop()
    waiting.push(command)
    return true
  }

  const settleWrites = (settled: Write[], error: string | null) => {
    for (const write of settled) {
      writes.delete(write)
      write.settle(error)
    }
  }

  const answerSave = async ({ id, path, content, base }: Extract<NeovimReport, { type: "save" }>, save: NeovimSessionHandlers["save"]) => {
    const isAutomatic = [...writes].some((write) => write.path === path)
    const mayWriteAnew = !isAutomatic && toldGone.delete(path)
    try {
      const stored = await save(content, path, base).catch((error: unknown) => {
        if (!isFileGone(error)) throw error
        // The app shows this refusal as plain text. Twice, as the first `:w` of a gone file is refused too
        if (isAutomatic) throw new Error(`${error.message} Click into the text and type :w twice to write it anew.`)
        if (mayWriteAnew) return save(content, path, "")
        toldGone.add(path)
        throw offeringToWriteAnew(error)
      })
      sendFrame({ type: "saved", id, content: stored })
    } catch (error) {
      sendFrame({ type: "saved", id, error: errorMessage(error, "Save failed") })
    }
  }

  const answerClipboardRead = async ({ id, path }: Extract<NeovimReport, { type: "clipboard_read" }>, readClipboard: NeovimSessionHandlers["readClipboard"]) => {
    try {
      sendFrame({ type: "clipboard", id, text: await readClipboard(path) })
    } catch (error) {
      sendFrame({ type: "clipboard", id, error: errorMessage(error, "Could not read the clipboard") })
    }
  }

  const startNeovim = () => {
    if (requestedOpen === null || isOpenSent || !isConnected()) return
    const frame = requestedOpen()
    isOpenSent = true
    sentSize = { rows: frame.rows, cols: frame.cols }
    sendFrame(frame)
    waiting?.forEach(sendFrame)
    waiting = null
    if (isBackgroundLight !== null) sendFrame({ type: "background", light: isBackgroundLight })
  }

  const connect = (handlers: NeovimSessionHandlers) => {
    let exitCode: number | null = null
    const receive = (report: NeovimReport) => {
      switch (report.type) {
        case "exit": exitCode = report.code; return
        case "save": void answerSave(report, handlers.save); return
        case "clipboard_read": void answerClipboardRead(report, handlers.readClipboard); return
        case "written": settleWrites([...writes].filter(({ path }) => path === report.path), report.error); return
        case "yank": handlers.yanked(report.content); return
        case "unsaved": handlers.unsavedChanged(report.path, report.content); return
        case "leave": handlers.left(); return
        default: handlers.appEvent(report)
      }
    }

    socket = new WebSocket(neovimSessionUrl())
    socket.binaryType = "arraybuffer"
    socket.onopen = startNeovim
    socket.onmessage = ({ data }: MessageEvent<ArrayBuffer | string>) => {
      if (typeof data === "string") receive(JSON.parse(data))
      else handlers.output(new Uint8Array(data))
    }
    socket.onclose = ({ code }) => {
      if (isClosed) return
      waiting = null
      settleWrites([...writes], "Lost the connection to Neovim")
      handlers.ended(exitCode, code)
    }
  }

  return {
    connect,
    open: (openFrame) => {
      requestedOpen = openFrame
      startNeovim()
    },
    isOpen,
    send,
    sendInput: (bytes) => { if (isOpen()) socket?.send(bytes) },
    resize: ({ rows, cols }) => {
      if (!isOpen() || (sentSize?.rows === rows && sentSize.cols === cols)) return
      sentSize = { rows, cols }
      sendFrame({ type: "resize", rows, cols })
    },
    setBackground: (isLight) => {
      if (isLight === isBackgroundLight) return
      isBackgroundLight = isLight
      sendFrame({ type: "background", light: isLight })
    },
    saveUnsaved: (path) => new Promise((resolve, reject) => {
      if (!send({ type: "write", path })) {
        resolve()
        return
      }
      writes.add({ path, settle: (error) => { if (error === null) resolve(); else reject(new Error(error)) } })
    }),
    close: () => {
      isClosed = true
      waiting = null
      settleWrites([...writes], "Neovim was closed")
      socket?.close()
    },
  }
}
