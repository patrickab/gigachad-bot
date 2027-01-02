// One Neovim session over several files on disk: the shown one and those shown before, each kept in step with its file.
"use client"

import { useCallback, useEffect, useEffectEvent, useRef, useState, type RefObject } from "react"
import { useNeovimTerminal, type NeovimSelection, type NeovimStatus } from "./NeovimEditor"
import type { NeovimCommand } from "./neovimProtocol"
import type { TerminalHandle } from "./terminalSlot"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { loadFailureOf, type FileLoadFailure } from "@/hooks/useRootFileDocument"
import { loadFileViewerText, writeRootFile, onFileMove, syncCursorReady } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"

/** A place in a file: 1-based `line`, 0-based UTF-8 byte `column`. */
interface Spot { path: string; line: number; column: number }

interface WorkbenchEditorOptions {
  /** The shown file. A change switches Neovim to it. */
  path: string
  /** Whether Neovim may run. */
  enabled: boolean
  /** Neovim shows another buffer (`:bnext`), or a file that could not be opened goes back to the one it shows. */
  onPathChange: (path: string) => void
  /** A `:w` left the file at `path` holding `text`. */
  onSaved?: (text: string, path: string) => void
  /** `:q` in Neovim. An owner that stays mounted has a fresh session when it shows the editor again. */
  onClose: () => void
  /** Visual-mode `<leader>a` picked lines; without a handler the keymap is not installed. */
  onSelection?: (selection: NeovimSelection) => void
  /** Normal-mode `<leader>v` in a `.tex` buffer, `line` is 1-based. */
  onForwardSearch?: (path: string, line: number) => void
  /** Why a file did not open or Neovim did not take a command, null after the next success. */
  onNotice: (notice: string | null) => void
}

export interface WorkbenchEditor {
  terminal: TerminalHandle | null
  status: NeovimStatus
  /** Start a fresh session with the first file and the shown one. Unsaved edits are gone. */
  restart: () => void
  /** The first file's text, null while it loads or after a failed load. */
  content: string | null
  /** Why the first file could not load. */
  loadError: FileLoadFailure | null
  /** Every file open in Neovim and its text on disk as last read or saved. */
  synced: RefObject<ReadonlyMap<string, string>>
  /** False when Neovim did not take `command`, `onNotice` then gets `refusal`. */
  send: (command: NeovimCommand, refusal: string) => boolean
  /** Save the shown file's unsaved edits like `:w`. Rejects with the reason when it could not. */
  saveUnsaved: () => Promise<void>
  /** Save every open file, for use before something ends the session. Rejects with the reason when one could not be saved, also for unsaved edits of a deleted one. */
  saveAll: () => Promise<void>
  /** Put the cursor on 1-based `line` and 0-based UTF-8 byte `column` of the file at `path`, showing that file first through `onPathChange`. Waits for a session that is still to open, a stopped one refuses it through `onNotice`. */
  reveal: (path: string, line: number, column?: number) => void
}

/**
 * Edit the file at `path` in Neovim. Files shown before stay open as hidden buffers of the same session, with their unsaved edits.
 *
 * - The session lives until this unmounts, whether or not the editor is on screen. `:q`, a restart and unmounting discard unsaved edits
 * - `:w` writes the file, merged with what others wrote since. A refused write leaves the edits unsaved in Neovim
 * - A change of an open file on disk is merged into its unsaved edits, which stay unsaved. Where both changed a line, the disk wins
 * - A renamed file keeps its buffer and unsaved edits
 * - `saveAll` does not bring a deleted file back and rejects when it has unsaved edits, a repeated `:w` writes it anew
 */
export function useWorkbenchEditor({ path, enabled, onPathChange, onSaved, onClose, onSelection, onForwardSearch, onNotice }: WorkbenchEditorOptions): WorkbenchEditor {
  // Stays when the first file is renamed: another key would end the session
  const [sessionKey] = useState(path)
  const [startPath, setStartPath] = useState(path)
  const [synced, setSynced] = useState<ReadonlyMap<string, string>>(() => new Map())
  // Read between renders as well
  const syncedRef = useRef(synced)
  const [loadError, setLoadError] = useState<FileLoadFailure | null>(null)
  // The path Neovim shows. Not state: it must be right before the owner's path catches up
  const shown = useRef(path)
  // The path Neovim showed before the latest `open_file`, back on screen when that file cannot load
  const shownBefore = useRef(path)
  const [restarts, setRestarts] = useState(0)
  // What `reveal` asked for while its file or the session was not there yet
  const pendingSpot = useRef<Spot | null>(null)

  const updateSynced = useCallback((change: (next: Map<string, string>) => void) => {
    const next = new Map(syncedRef.current)
    change(next)
    syncedRef.current = next
    setSynced(next)
  }, [])

  useEffect(() => {
    let cancelled = false
    // After the change feed holds its head, so a change racing this read still arrives as an event
    syncCursorReady().then(() => loadFileViewerText(sessionKey)).then(
      (text) => { if (!cancelled) updateSynced((next) => { next.set(sessionKey, text) }) },
      (cause: unknown) => { if (!cancelled) setLoadError(loadFailureOf(cause)) },
    )
    return () => { cancelled = true }
  }, [sessionKey, updateSynced])

  // Saves and reads of changed files run one at a time, so no read answers with text a save has replaced meanwhile
  const queue = useRef<Promise<unknown>>(Promise.resolve())
  const enqueue = useCallback(<T,>(task: () => Promise<T>): Promise<T> => {
    const run = queue.current.then(task)
    queue.current = run.catch(() => {})
    return run
  }, [])
  const save = (text: string, savedPath: string, base: string) => enqueue(async () => {
    const stored = await writeRootFile(savedPath, text, base) ?? text
    updateSynced((next) => { if (next.has(savedPath)) next.set(savedPath, stored) })
    onSaved?.(stored, savedPath)
    return stored
  })

  const switchedTo = ({ path: target }: { path: string }) => {
    if (target === shown.current) return
    shown.current = target
    onPathChange(target)
  }

  // The file stays in `synced`: it may be open with unsaved edits, when only the jump to its line failed
  const openFailed = ({ path: failedPath, message }: { path: string; message: string }) => {
    onNotice(message)
    if (failedPath !== shown.current) return
    shown.current = shownBefore.current
    onPathChange(shown.current)
  }

  const startText = synced.get(startPath)
  const canStart = enabled && startText !== undefined
  // Connects while the first text is read. A file that cannot be read ends that
  const opening = enabled && loadError === null ? { key: sessionKey, path: startPath, filename: baseName(startPath), content: startText ?? null } : null
  const startOver = (restartSession: () => void) => {
    restartSession()
    updateSynced((next) => {
      for (const key of next.keys()) if (key !== startPath) next.delete(key)
    })
    shown.current = startPath
    shownBefore.current = startPath
    setRestarts((count) => count + 1)
  }
  const quit = (restartSession: () => void) => {
    onClose()
    startOver(restartSession)
  }
  const editor = useNeovimTerminal(opening, save, quit, {
    askKeymap: onSelection !== undefined,
    shownPath: () => shown.current,
    on: {
      selection: onSelection,
      switched: switchedTo,
      open_failed: openFailed,
      forward_search: onForwardSearch && (({ path: target, line }) => onForwardSearch(target, line)),
    },
  })
  const { send: sendCommand, saveUnsaved: saveBuffer } = editor

  const pull = useCallback(async (changedPath: string) => {
    let text: string
    try {
      text = await loadFileViewerText(changedPath)
    } catch {
      // A missing file mid-write is normal, the write that completes it reports again
      return
    }
    if (!syncedRef.current.has(changedPath) || text === syncedRef.current.get(changedPath)) return
    // Kept also when no session takes it (stopped, or Neovim off): the rendered pane shows it and a restart opens it
    sendCommand({ type: "set_content", content: text, path: changedPath })
    updateSynced((next) => { next.set(changedPath, text) })
  }, [sendCommand, updateSynced])
  useFollowFiles([...synced.keys()], (changedPath) => { void enqueue(() => pull(changedPath)) })

  const send = (command: NeovimCommand, refusal: string) => {
    const taken = sendCommand(command)
    onNotice(taken ? null : refusal)
    return taken
  }

  const reveal = (target: string, line: number, column = 0) => {
    if (target !== shown.current || !canStart) {
      pendingSpot.current = { path: target, line, column }
      if (target !== shown.current) onPathChange(target)
      return
    }
    pendingSpot.current = null
    send({ type: "open_file", path: target, line, column }, "Neovim is not ready, the line was not shown")
  }

  const showShownAgain = useEffectEvent(() => onPathChange(shown.current))
  const reportOpen = useEffectEvent(onNotice)
  const hasSession = canStart && editor.status.state !== "stopped"
  // Shows the owner's `path` in a session that shows another file
  useEffect(() => {
    if (pendingSpot.current?.path !== path) pendingSpot.current = null
    const isInPlace = path === shown.current && pendingSpot.current === null
    if (!hasSession || isInPlace) return
    let cancelled = false
    const show = async () => {
      let loaded: string | undefined
      if (!syncedRef.current.has(path)) {
        try {
          loaded = await loadFileViewerText(path)
        } catch (cause) {
          if (cancelled) return
          reportOpen(errorMessage(cause, `Could not open ${baseName(path)}`))
          showShownAgain()
          return
        }
      }
      // A session that ended meanwhile takes nothing: its restart shows the file
      if (cancelled || !sendCommand({ type: "open_file", path, line: pendingSpot.current?.line, column: pendingSpot.current?.column })) return
      pendingSpot.current = null
      if (path !== shown.current) shownBefore.current = shown.current
      shown.current = path
      reportOpen(null)
      if (loaded !== undefined) updateSynced((next) => { next.set(path, loaded) })
    }
    void show()
    return () => { cancelled = true }
  }, [path, hasSession, restarts, sendCommand, updateSynced])

  const renameBuffer = useEffectEvent((from: string, to: string) => {
    const text = syncedRef.current.get(from)
    if (text === undefined) return
    sendCommand({ type: "renamed", from, path: to })
    updateSynced((next) => {
      next.delete(from)
      next.set(to, text)
    })
    if (shown.current === from) shown.current = to
    setStartPath((current) => current === from ? to : current)
  })
  useEffect(() => onFileMove(({ from, to }) => renameBuffer(from, to)), [])

  return {
    terminal: editor.terminal,
    status: editor.status,
    restart: () => startOver(editor.restart),
    content: startText ?? null,
    loadError,
    saveUnsaved: useCallback(() => saveBuffer(path), [saveBuffer, path]),
    saveAll: useCallback(async () => {
      const open = new Set([...syncedRef.current.keys(), path])
      await Promise.all([...open].map(saveBuffer))
    }, [saveBuffer, path]),
    synced: syncedRef,
    send,
    reveal,
  }
}
