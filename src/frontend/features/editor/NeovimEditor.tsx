// Neovim in an xterm terminal over the backend's Neovim session socket, editing one file at a time.
// - The socket is opened directly (interactive PTY, outside the data layer); resizes are debounced to avoid redraw flicker
// - A yank reaches the clipboard through `lib/copyText`, which also works on pages without https
"use client"

import { useCallback, useEffect, useEffectEvent, useRef, useState } from "react"
import "@xterm/xterm/css/xterm.css"
import { cn, errorMessage } from "@/lib/utils"
import { copyText } from "@/lib/copyText"
import { retryImport } from "@/lib/retryImport"
import { neovimSessionUrl } from "@/lib/client"
import { interactionPainted } from "@/lib/perf"
import { readClipboardForPaste, storeClipboardImage } from "./clipboardPaste"
import { TERMINAL_FONT_SIZE, terminalTheme } from "./terminalTheme"
import { POLICY_VIOLATION, openWhenVisible, useTerminalSlot, type TerminalHandle } from "./terminalSlot"
import { QUEUES_WHILE_CONNECTING, dispatchNeovimEvent, wireFrame, type NeovimCommand, type NeovimEvent, type NeovimEventHandlers, type NeovimSessionFrame } from "./neovimProtocol"

/** Quiet time after the last size change before the terminal refits: a resize redraws all of Neovim, so fitting during a drag or panel animation flickers. Meanwhile the terminal keeps its size, clipped or padded by the slot. */
const FIT_SETTLE_MS = 150
/** Longest wait for Neovim's redraw after a resize before xterm resizes anyway. */
const REDRAW_TIMEOUT_MS = 500
// Synchronized output (DEC mode 2026): xterm holds rendering in between, Neovim wraps each redraw in it.
const SYNC_START = "\x1b[?2026h"
const SYNC_END = "\x1b[?2026l"
// Shift+Enter and Ctrl+Enter as the kitty keyboard protocol writes them: key 13 with the shift (2) or ctrl (5) modifier
const SHIFT_ENTER = "\x1b[13;2u"
const CTRL_ENTER = "\x1b[13;5u"
// One char per byte, so the ASCII marker can be found in raw PTY output
const BYTE_DECODER = new TextDecoder("latin1")

export type NeovimTerminal = TerminalHandle

export type NeovimStatus =
  | { state: "running" }
  | { state: "stopped"; message: string }

export interface NeovimDocument {
  /** Restarts the session when it changes. */
  key: string
  /** App path: absolute for file-root files, so `nvim` starts in their mounted root. */
  path: string
  filename: string
  content: string
  base_content?: string
  /** The buffer holds a notebook as percent text: `path` is `<notebook>.ipynb<ext>` and never touches the disk, Shift+Enter and Ctrl+Enter reach Neovim as `<S-CR>` and `<C-CR>` (run cell). */
  notebook?: boolean
}

/** Lines picked in visual mode with the ask keymap, 1-based and inclusive, `text` is those full lines of the file at `path`. */
export type NeovimSelection = Omit<Extract<NeovimEvent, { type: "selection" }>, "type">

/** Sends a command to the backend session. While the socket connects it waits for the open frame when its queue rule says so. */
type SendCommand = (command: NeovimCommand) => boolean

interface NeovimOptions {
  /** Install visual-mode `<leader>a`, which reports the selected lines as a `selection` event. */
  askKeymap?: boolean
  /** The path of the buffer on screen, what a pasted image is stored next to. The document's own path without it, right while the session shows one buffer. */
  shownPath?: () => string
  /** Handlers for the app events the session reports. */
  on?: NeovimEventHandlers
}

/** Move focus from the terminal in `host` to the closest focusable element around it, else to the page. */
function giveFocusBack(host: HTMLElement) {
  const around = host.parentElement?.closest<HTMLElement>("[tabindex]")
  if (around) around.focus({ preventScroll: true })
  else if (window.document.activeElement instanceof HTMLElement) window.document.activeElement.blur()
}

/** The PNG a paste carries, null when the clipboard holds none or also plain text (copied spreadsheet cells come with a picture and paste as text). */
function pastedImage(clipboard: DataTransfer | null): Blob | null {
  if (!clipboard) return null
  const items = Array.from(clipboard.items)
  if (items.some((item) => item.kind === "string" && item.type === "text/plain")) return null
  return items.find((item) => item.kind === "file" && item.type === "image/png")?.getAsFile() ?? null
}

const NOTHING_UNSAVED: ReadonlyMap<string, string> = new Map()

/** Run one backend Neovim session for `document`, which is its first buffer.
 *
 * - `:w` of any buffer calls `save(text, path, base)`, whose resolved text replaces that buffer if it differs. `base` is the stored text `text` was made from, to save over
 * - Yanks (`y`) and deletes (`x`, `d`, `c`) are copied to the browser clipboard
 * - Esc in normal mode gives focus back to the app (`leave`): the closest focusable element around the terminal, else the page
 * - `:q` with exit code 0 calls `onQuit`, whose `restart` starts a fresh session for an owner that stays mounted
 * - `send(command)` sends a `NeovimCommand`, true when the session took it, false without a session
 *   - `open_file` shows the buffer of another file, loading it from disk when it is not open yet. With `line` the cursor goes to that 1-based line and 0-based UTF-8 byte `column` (0 without one), also when the file is already shown. The buffer shown before
 *     stays loaded with its unsaved edits, nothing is saved. Sent while the session connects it waits for the socket
 *   - `set_content` hands text that is already on disk to the buffer of `path`, hidden or shown. While the session is opening the latest text per path waits for the open frame
 *     - An unmodified buffer is replaced (one undo step) and stays unmodified
 *     - A modified buffer gets the text merged into its unsaved edits, the agent's lines win where both changed, and stays modified
 *   - `edit_content` puts an edit made from a text with unsaved edits into the buffer, unsaved like them. False while the session is not open
 *   - `renamed` renames the buffer of `from` (kept while connecting too), keeping its text and unsaved edits. A changed `document.path` under the same `key` renames the buffer of the previous path
 *   - `insert_lines` inserts lines below the cursor of the shown buffer, `insert_frame` a Beamer frame after the frame under the cursor (at the cursor outside one), cursor on its title. Both false while the session is not open
 * - Neovim's `p` and `"+p` ask the browser clipboard (`clipboard_read`). A screenshot is stored in the image folder next to the shown LaTeX or Markdown file and pasted as its reference, text as text, a failure is shown in Neovim. Ctrl+Shift+V of a screenshot is stored the same way and sent as `insert_image` with its placeholder path, filling an `example-image` placeholder on the cursor line
 * - Unmounting or a new `document.key` discards unsaved edits
 * - A `notebook` document's buffer is virtual (never read from or written to disk), `:w` still calls `save`. Shift+Enter and Ctrl+Enter are sent as `<S-CR>` and `<C-CR>`, the cell they ran arrives as `run_cell`
 * - `unsaved` holds the text of each Markdown buffer that has unsaved edits, by path, following the typing. Empty without a session
 * - `saveUnsaved(path)` saves that buffer like `:w`. It rejects with the reason when the text was not stored, without a session there is nothing to save
 * - App events (`NeovimEvent`) go to their handler in `options.on`
 */
export function useNeovimTerminal(document: NeovimDocument | null, save: (text: string, path: string, base: string) => Promise<string>, onQuit: (restart: () => void) => void, options: NeovimOptions = {}) {
  const [terminal, setTerminal] = useState<NeovimTerminal | null>(null)
  const [status, setStatus] = useState<NeovimStatus>({ state: "running" })
  const [generation, setGeneration] = useState(0)
  const restart = useCallback(() => setGeneration((value) => value + 1), [])
  const [unsaved, setUnsaved] = useState(NOTHING_UNSAVED)
  const readDocument = useEffectEvent(() => document)
  const readOptions = useEffectEvent(() => options)
  const saveText = useEffectEvent(save)
  const quit = useEffectEvent(onQuit)
  const sendRef = useRef<SendCommand | null>(null)
  const shownRef = useRef<{ key: string; path: string } | null>(null)
  // The text `set_content` took while the session was opening, by path. Null when no session is opening
  const pendingContentRef = useRef<Map<string, string> | null>(null)
  const send = useCallback((command: NeovimCommand) => {
    if (sendRef.current?.(command)) return true
    if (command.type !== "set_content" || !pendingContentRef.current) return false
    pendingContentRef.current.set(command.path, command.content)
    return true
  }, [])

  const writes = useRef(new Set<{ path: string; settle: (error: string | null) => void }>())
  const settleWrites = useCallback((error: string | null, path?: string) => {
    for (const write of [...writes.current]) {
      if (path !== undefined && write.path !== path) continue
      writes.current.delete(write)
      write.settle(error)
    }
  }, [])
  const saveUnsaved = useCallback((path: string) => new Promise<void>((resolve, reject) => {
    const write = { path, settle: (error: string | null) => { if (error === null) resolve(); else reject(new Error(error)) } }
    writes.current.add(write)
    if (!send({ type: "write", path })) settleWrites(null, path)
  }), [send, settleWrites])

  const documentKey = document?.key ?? null
  const documentPath = document?.path ?? null
  useEffect(() => {
    const previous = shownRef.current
    shownRef.current = documentKey === null || documentPath === null ? null : { key: documentKey, path: documentPath }
    if (previous && previous.key === documentKey && documentPath !== null && previous.path !== documentPath) send({ type: "renamed", from: previous.path, path: documentPath })
  }, [documentKey, documentPath, send])

  useEffect(() => {
    const opened = readDocument()
    const withAskKeymap = readOptions().askKeymap ?? false
    if (documentKey === null || !opened) return
    let disposed = false
    let dispose = () => {}
    const pendingContent = new Map<string, string>()
    pendingContentRef.current = pendingContent

    void (async () => {
      let modules
      try {
        modules = await retryImport(() => Promise.all([import("@xterm/xterm"), import("@xterm/addon-fit"), import("@xterm/addon-webgl")]))
      } catch {
        if (!disposed) setStatus({ state: "stopped", message: "Could not load the terminal. Restart to try again." })
        return
      }
      if (disposed) return
      const [{ Terminal }, { FitAddon }, { WebglAddon }] = modules
      const host = window.document.createElement("div")
      host.className = "h-full w-full font-mono"
      const xterm = new Terminal({ fontSize: TERMINAL_FONT_SIZE, cursorBlink: true, theme: terminalTheme(window.document.body).theme })
      const fitAddon = new FitAddon()
      xterm.loadAddon(fitAddon)

      const socket = new WebSocket(neovimSessionUrl())
      socket.binaryType = "arraybuffer"
      let exitCode: number | null = null
      const send = (data: string | Uint8Array<ArrayBuffer>) => { if (socket.readyState === WebSocket.OPEN) socket.send(data) }
      const sendSessionFrame = (frame: NeovimSessionFrame) => send(JSON.stringify(frame))
      const encoder = new TextEncoder()
      let sentSize = ""
      const sendSize = (rows: number, cols: number) => {
        if (`${rows}x${cols}` === sentSize) return
        sentSize = `${rows}x${cols}`
        sendSessionFrame({ type: "resize", rows, cols })
      }

      // Commands wait for the open frame when the socket is still connecting and their queue rule says so. False when the frame was not taken.
      const queued: string[] = []
      const sendCommand: SendCommand = (command) => {
        const text = JSON.stringify(wireFrame(command))
        if (socket.readyState === WebSocket.OPEN) send(text)
        else if (socket.readyState === WebSocket.CONNECTING && QUEUES_WHILE_CONNECTING[command.type]) queued.push(text)
        else return false
        return true
      }

      // A pasted PNG (Ctrl+Shift+V) is stored next to the shown file and fills an `example-image` placeholder on the cursor line, else its reference is inserted below the cursor.
      // Capturing at the host stops the paste before xterm's own handler on its textarea
      host.addEventListener("paste", (event) => {
        const image = pastedImage(event.clipboardData)
        if (!image) return
        event.preventDefault()
        event.stopPropagation()
        storeClipboardImage(readOptions().shownPath?.() ?? readDocument()?.path ?? "", image).then(
          (stored) => sendCommand({ type: "insert_image", path: stored.placeholder_path, reference: stored.reference }),
          (error) => sendCommand({ type: "message", text: errorMessage(error, "Could not store the image") }),
        )
      }, true)

      // A resize swaps in one frame, so the text never flickers: Neovim redraws for the new size first, its
      // output is held, then xterm resizes and parses it under synchronized output, painting only the result.
      // `scanned` keeps the held output's tail, so a sync end split across two messages is still found
      let pendingResize: { rows: number; cols: number; held: Uint8Array[]; scanned: string; timer: ReturnType<typeof setTimeout> } | null = null
      const applyResize = (redrawn: boolean) => {
        const resize = pendingResize
        if (!resize) return
        pendingResize = null
        clearTimeout(resize.timer)
        xterm.write(SYNC_START, () => {
          xterm.resize(resize.cols, resize.rows)
          // The slot may have changed size again meanwhile
          setTimeout(fit)
        })
        resize.held.forEach((chunk) => xterm.write(chunk))
        if (!redrawn) xterm.write(SYNC_END)
      }

      socket.onopen = () => {
        sentSize = `${xterm.rows}x${xterm.cols}`
        sendSessionFrame({ type: "open", path: opened.path, filename: opened.filename, content: opened.content, base_content: opened.base_content, notebook: opened.notebook, rows: xterm.rows, cols: xterm.cols, ask_keymap: withAskKeymap })
        queued.splice(0).forEach(send)
        for (const [path, content] of pendingContent) sendCommand({ type: "set_content", content, path })
        pendingContent.clear()
        pendingContentRef.current = null
        if (backgroundIsLight !== null) sendBackground(backgroundIsLight)
      }
      // The end of the output so far, where a redraw's end marker split between two chunks starts
      let outputTail = ""
      // A redraw that reached its end shows the buffer, which is when an opened file counts as shown
      const markRedraw = (chunk: Uint8Array) => {
        const scanned = outputTail + BYTE_DECODER.decode(chunk)
        outputTail = scanned.slice(1 - SYNC_END.length)
        const key = readOptions().shownPath?.() ?? readDocument()?.path
        if (scanned.includes(SYNC_END)) interactionPainted("open_file", "shown", { key })
      }
      socket.onmessage = async (event: MessageEvent<ArrayBuffer | string>) => {
        if (typeof event.data !== "string") {
          const chunk = new Uint8Array(event.data)
          markRedraw(chunk)
          if (!pendingResize) { xterm.write(chunk); return }
          pendingResize.held.push(chunk)
          const scanned = pendingResize.scanned + BYTE_DECODER.decode(chunk)
          if (scanned.includes(SYNC_END)) applyResize(true)
          else pendingResize.scanned = scanned.slice(1 - SYNC_END.length)
          return
        }
        const message = JSON.parse(event.data)
        if (message.type === "exit") exitCode = message.code
        if (message.type === "yank") { copyText(message.content).catch(() => {}); return } // No button to show a failure on
        if (message.type === "written") { settleWrites(message.error, message.path); return }
        if (message.type === "unsaved") {
          setUnsaved((current) => {
            const next = new Map(current)
            if (message.content === null) next.delete(message.path)
            else next.set(message.path, message.content)
            return next
          })
          return
        }
        if (message.type === "leave") { giveFocusBack(host); return }
        if (dispatchNeovimEvent(readOptions().on ?? {}, message)) return
        if (message.type === "clipboard_read") {
          try {
            sendSessionFrame({ type: "clipboard", id: message.id, text: await readClipboardForPaste(message.path) })
          } catch (error) {
            sendSessionFrame({ type: "clipboard", id: message.id, error: errorMessage(error, "Could not read the clipboard") })
          }
          return
        }
        if (message.type !== "save") return
        try {
          sendSessionFrame({ type: "saved", id: message.id, content: await saveText(message.content, message.path, message.base) })
        } catch (error) {
          sendSessionFrame({ type: "saved", id: message.id, error: errorMessage(error, "Save failed") })
        }
      }
      socket.onclose = (event) => {
        if (disposed) return
        setUnsaved(NOTHING_UNSAVED)
        settleWrites("Lost the connection to Neovim")
        if (exitCode === 0) { quit(restart); return }
        setStatus({ state: "stopped", message: stoppedMessage(exitCode, event.code) })
      }
      xterm.onData((data) => send(encoder.encode(data)))
      // xterm sends a plain Enter for Shift+Enter and Ctrl+Enter, which Neovim cannot tell from Enter. The CSI-u form is what a terminal with the kitty keyboard protocol sends
      xterm.attachCustomKeyEventHandler((event) => {
        if (!readDocument()?.notebook || event.key !== "Enter" || event.shiftKey === event.ctrlKey || event.altKey || event.metaKey) return true
        event.preventDefault()
        if (event.type === "keydown") send(encoder.encode(event.shiftKey ? SHIFT_ENTER : CTRL_ENTER))
        return false
      })
      xterm.onBinary((data) => send(Uint8Array.from(data, (char) => char.charCodeAt(0))))
      xterm.onResize(({ rows, cols }) => sendSize(rows, cols))

      const fit = () => {
        const state = openWhenVisible(xterm, host, WebglAddon)
        if (state === "hidden") return
        if (state === "opened") { fitAddon.fit(); return }
        const size = fitAddon.proposeDimensions()
        if (!size || Number.isNaN(size.cols) || Number.isNaN(size.rows) || pendingResize) return
        if (size.cols === xterm.cols && size.rows === xterm.rows) return
        if (socket.readyState !== WebSocket.OPEN) { xterm.resize(size.cols, size.rows); return }
        pendingResize = { ...size, held: [], scanned: "", timer: setTimeout(() => applyResize(false), REDRAW_TIMEOUT_MS) }
        sendSize(size.rows, size.cols)
      }

      // Neovim's 'background' follows the theme behind the terminal, set by the backend over RPC. Its own startup
      // query (OSC 11) races the slot's styling and misses a theme picked before reconnecting
      let backgroundIsLight: boolean | null = null
      const sendBackground = (light: boolean) => sendSessionFrame({ type: "background", light })
      const applyTheme = (parent: HTMLElement) => {
        const { theme, isLight, minimumContrast } = terminalTheme(parent)
        xterm.options.theme = theme
        xterm.options.minimumContrastRatio = minimumContrast
        if (isLight !== backgroundIsLight) sendBackground(isLight)
        backgroundIsLight = isLight
      }

      setStatus({ state: "running" })
      setTerminal({
        attach: (parent) => { parent.appendChild(host); applyTheme(parent); fit() },
        detach: () => host.remove(),
        fit,
        restyle: () => { if (host.parentElement) applyTheme(host.parentElement) },
        focus: () => xterm.focus(),
      })
      sendRef.current = sendCommand
      dispose = () => { sendRef.current = null; if (pendingResize) clearTimeout(pendingResize.timer); socket.close(); xterm.dispose() }
    })()

    return () => {
      disposed = true
      pendingContentRef.current = null
      dispose()
      setTerminal(null)
      setUnsaved(NOTHING_UNSAVED)
      settleWrites("Neovim was closed")
    }
  }, [documentKey, generation, restart, settleWrites])

  return { terminal, status, restart, send, unsaved, saveUnsaved }
}

function stoppedMessage(exitCode: number | null, closeCode: number): string {
  if (exitCode !== null) return `Neovim exited with code ${exitCode}.`
  if (closeCode === POLICY_VIOLATION) return "Neovim is not enabled for this account."
  return "Lost the connection to Neovim. Unsaved changes are gone."
}

/** Show `terminal` here. Keys stop at this element, so app shortcuts never steal them. */
export function NeovimEditor({ terminal, status, onRestart, className }: {
  terminal: NeovimTerminal | null
  status: NeovimStatus
  onRestart: () => void
  className?: string
}) {
  const slotRef = useTerminalSlot(terminal, FIT_SETTLE_MS)

  return (
    <div ref={slotRef} data-terminal className={cn("relative min-h-0 flex-1 overflow-hidden bg-page px-2 pt-1", className)}>
      {status.state === "stopped" && <NeovimStopped message={status.message} action="Restart Neovim" onAction={onRestart} />}
    </div>
  )
}

/** Neovim's stopped page: an optional `message` over one button, filling its positioned parent. */
export function NeovimStopped({ message, action, onAction }: { message?: string; action: string; onAction: () => void }) {
  return (
    <div className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-2 bg-page text-xs text-ink-faint">
      {message !== undefined && <span>{message}</span>}
      <button onClick={onAction} className="rounded px-2 py-1 text-ink-subtle hover:text-ink hover:bg-hover transition-colors">
        {action}
      </button>
    </div>
  )
}
