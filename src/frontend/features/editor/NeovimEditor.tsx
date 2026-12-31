// Neovim as an editor component: the hook that runs a backend session for a document, and the view that shows it.
"use client"

import { useCallback, useEffect, useEffectEvent, useRef, useState } from "react"
import { cn } from "@/lib/utils"
import { copyText } from "@/lib/copyText"
import { interactionPainted } from "@/lib/perf"
import { readClipboardForPaste, storePastedImages } from "./clipboardPaste"
import { createNeovimDisplay, loadTerminalLibraries, type NeovimDisplay } from "./neovimDisplay"
import { dispatchNeovimEvent, type NeovimCommand, type NeovimEvent, type NeovimEventHandlers } from "./neovimProtocol"
import { createNeovimSession, type NeovimSession } from "./neovimSession"
import { POLICY_VIOLATION, useTerminalSlot, type TerminalHandle } from "./terminalSlot"

/** Quiet time after the last size change before the terminal refits: a resize redraws all of Neovim, so fitting during a drag flickers. */
const FIT_SETTLE_MS = 150

export type NeovimStatus =
  | { state: "running" }
  | { state: "stopped"; message: string }

export interface NeovimDocument {
  /** Names the session: another key starts a new one. */
  key: string
  /** Absolute for a file on disk, so Neovim starts in its mounted root. Another path under the same key renames the buffer. */
  path: string
  filename: string
  /** Null while it is being read: the session connects meanwhile, and Neovim starts with the text. */
  content: string | null
  base_content?: string
  /** The buffer holds a notebook as percent text and is never read from or written to disk. Shift+Enter and Ctrl+Enter run its cells. */
  notebook?: boolean
}

export type NeovimSelection = Omit<Extract<NeovimEvent, { type: "selection" }>, "type">

interface NeovimOptions {
  /** Install visual-mode `<leader>a`, which reports the selected lines as a `selection` event. */
  askKeymap?: boolean
  /** The path of the buffer on screen, which a pasted image is stored next to. By default the document's. */
  shownPath?: () => string
  on?: NeovimEventHandlers
}

const NOTHING_UNSAVED: ReadonlyMap<string, string> = new Map()

/**
 * Run one backend Neovim session for `document`, its first buffer.
 *
 * - The session lives until this unmounts, `document` becomes null or its key changes, also while no `NeovimEditor` shows it. All of these discard unsaved edits
 * - `:w` of any buffer calls `save`. `base` is the stored text `text` was made from; the buffer takes the resolved text, a rejection shows in Neovim and the edits stay unsaved
 * - `:q` calls `onQuit`, whose `restart` starts a fresh session
 * - `send` is false when the session did not take the command
 * - `unsaved` holds the text of each Markdown buffer with unsaved edits, by path
 * - `saveUnsaved(path)` saves that buffer like `:w` and rejects with the reason when the text was not stored. Without a session there is nothing to save
 */
export function useNeovimTerminal(document: NeovimDocument | null, save: (text: string, path: string, base: string) => Promise<string>, onQuit: (restart: () => void) => void, options: NeovimOptions = {}) {
  const [display, setDisplay] = useState<NeovimDisplay | null>(null)
  const [status, setStatus] = useState<NeovimStatus>({ state: "running" })
  const [generation, setGeneration] = useState(0)
  const restart = useCallback(() => setGeneration((value) => value + 1), [])
  const [unsaved, setUnsaved] = useState(NOTHING_UNSAVED)
  const readDocument = useEffectEvent(() => document)
  const readOptions = useEffectEvent(() => options)
  const saveText = useEffectEvent(save)
  const quit = useEffectEvent(onQuit)
  const sessionRef = useRef<NeovimSession | null>(null)
  const send = useCallback((command: NeovimCommand) => sessionRef.current?.send(command) ?? false, [])
  const saveUnsaved = useCallback(async (path: string) => { await sessionRef.current?.saveUnsaved(path) }, [])

  const documentKey = document?.key ?? null
  const documentPath = document?.path ?? null
  const namedRef = useRef<{ key: string; path: string } | null>(null)
  useEffect(() => {
    const previous = namedRef.current
    namedRef.current = documentKey === null || documentPath === null ? null : { key: documentKey, path: documentPath }
    if (previous && previous.key === documentKey && documentPath !== null && previous.path !== documentPath) send({ type: "renamed", from: previous.path, path: documentPath })
  }, [documentKey, documentPath, send])

  useEffect(() => {
    const opened = readDocument()
    if (documentKey === null || !opened) return
    const shownPath = () => readOptions().shownPath?.() ?? readDocument()?.path ?? opened.path
    const session = createNeovimSession()
    sessionRef.current = session
    let openedDisplay: NeovimDisplay | null = null
    let isClosed = false

    // Needs neither the terminal nor the text, so it does not wait for them
    session.connect({
      output: (bytes) => openedDisplay?.write(bytes),
      save: (text, path, base) => saveText(text, path, base),
      readClipboard: readClipboardForPaste,
      yanked: (text) => { copyText(text).catch(() => {}) }, // No button to show a failure on
      unsavedChanged: (path, text) => setUnsaved((current) => {
        const next = new Map(current)
        if (text === null) next.delete(path)
        else next.set(path, text)
        return next
      }),
      left: () => openedDisplay?.giveFocusBack(),
      appEvent: (event) => dispatchNeovimEvent(readOptions().on ?? {}, event),
      ended: (exitCode, closeCode) => {
        setUnsaved(NOTHING_UNSAVED)
        if (exitCode === 0) quit(restart)
        else setStatus({ state: "stopped", message: stoppedMessage(exitCode, closeCode) })
      },
    })

    const createDisplay = async () => {
      let libraries
      try {
        libraries = await loadTerminalLibraries()
      } catch {
        if (isClosed) return
        session.close()
        setStatus({ state: "stopped", message: "Could not load the terminal. Restart to try again." })
        return
      }
      if (isClosed) return
      openedDisplay = createNeovimDisplay(libraries, {
        isConnected: session.isOpen,
        hasCellKeys: opened.notebook ?? false,
        onInput: session.sendInput,
        onResize: session.resize,
        onBackground: session.setBackground,
        // The buffer is drawn, which is when an opened file counts as shown
        onRedrawn: () => interactionPainted("open_file", "shown", { key: shownPath() }),
      })
      storePastedImages(openedDisplay.host, shownPath, {
        onStored: (image) => session.send({ type: "insert_image", path: image.placeholder_path, reference: image.reference }),
        onFailed: (message) => session.send({ type: "message", text: message }),
      })
      setDisplay(openedDisplay)
    }
    void createDisplay()

    return () => {
      isClosed = true
      sessionRef.current = null
      session.close()
      openedDisplay?.dispose()
      setDisplay(null)
      setStatus({ state: "running" })
      setUnsaved(NOTHING_UNSAVED)
    }
  }, [documentKey, generation, restart])

  const isTextRead = document !== null && document.content !== null
  // After the slot's effect has placed the terminal, so Neovim starts in its final size
  useEffect(() => {
    const opened = readDocument()
    if (display === null || !isTextRead || !opened || opened.content === null) return
    const { path, filename, content, base_content, notebook } = opened
    const ask_keymap = readOptions().askKeymap ?? false
    sessionRef.current?.open(() => ({ type: "open", path, filename, content, base_content, notebook, ...display.size(), ask_keymap }))
  }, [display, isTextRead])

  return { terminal: display?.terminal ?? null, status, restart, send, unsaved, saveUnsaved }
}

function stoppedMessage(exitCode: number | null, closeCode: number): string {
  if (exitCode !== null) return `Neovim exited with code ${exitCode}.`
  if (closeCode === POLICY_VIOLATION) return "Neovim is not enabled for this account."
  return "Lost the connection to Neovim. Unsaved changes are gone."
}

/** Show `terminal` here. Keys stop at this element, so app shortcuts never steal them. */
export function NeovimEditor({ terminal, status, onRestart, className }: {
  terminal: TerminalHandle | null
  status: NeovimStatus
  onRestart: () => void
  className?: string
}) {
  const slotRef = useTerminalSlot(terminal, FIT_SETTLE_MS)

  return (
    <div ref={slotRef} data-owns-keys className={cn("relative min-h-0 flex-1 overflow-hidden bg-page px-2 pt-1", className)}>
      {status.state === "stopped" && <NeovimStopped message={status.message} action="Restart Neovim" onAction={onRestart} />}
    </div>
  )
}

/** Fills its positioned parent with one button and why Neovim is not running. */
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
