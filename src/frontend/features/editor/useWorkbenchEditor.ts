// One Neovim session over a workbench's files: the shown file plus every file shown since, as hidden buffers.
"use client"

import { useCallback, useEffect, useEffectEvent, useRef, useState, type RefObject } from "react"
import { useNeovimTerminal, type NeovimSelection, type NeovimStatus, type NeovimTerminal } from "./NeovimEditor"
import type { NeovimCommand } from "./neovimProtocol"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { loadFailureOf, type FileLoadFailure } from "@/hooks/useRootFileDocument"
import { loadFileViewerText, writeRootFile, onFileMove, syncCursorReady } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"

/** Time between tries to show a file while Neovim's session is not open yet. */
const OPEN_RETRY_MS = 200

interface WorkbenchEditorOptions {
  /** The shown file. The first path starts the session, another one under the same session switches Neovim's buffer to it. */
  path: string
  /** Whether Neovim may run. */
  enabled: boolean
  /** Neovim shows another buffer (`:bnext`), or a file that could not be opened goes back to the one it shows. */
  onPathChange: (path: string) => void
  /** A `:w` left the file at `path` holding `text`. */
  onSaved?: (text: string, path: string) => void
  /** `:q` in Neovim. */
  onClose: () => void
  /** Visual-mode `<leader>a` picked lines; without it the keymap is not installed. */
  onSelection?: (selection: NeovimSelection) => void
  /** Normal-mode `<leader>v` in a `.tex` buffer asked for the PDF spot of 1-based `line` of the file at `path`. */
  onForwardSearch?: (path: string, line: number) => void
  /** What went wrong beside the editor (a file that did not open, a command Neovim could not take), null after the next success. */
  onNotice: (notice: string | null) => void
}

export interface WorkbenchEditor {
  terminal: NeovimTerminal | null
  status: NeovimStatus
  restart: () => void
  /** The text the session opens with: the first file's, null while it loads or after a failed load. */
  content: string | null
  /** Why the first file could not load, null otherwise. */
  loadError: FileLoadFailure | null
  /** The shown file's text on disk as last read or saved, null while unknown. */
  shownText: string | null
  /** The shown file's text in Neovim while it has unsaved edits, null otherwise. Markdown files only. */
  unsavedText: string | null
  /** Put the edit from `base` to `next` into the shown file's buffer, unsaved. False while the session is not open. */
  editUnsaved: (next: string, base: string) => boolean
  /** Every file open in Neovim and its text on disk as last read or saved. */
  synced: RefObject<ReadonlyMap<string, string>>
  /** Read the open file at `path` and take what it holds now like a change from outside. Never rejects. */
  refresh: (path: string) => Promise<void>
  /** Hand `command` to Neovim. False while the session is not open, `onNotice` then gets `refusal`. */
  send: (command: NeovimCommand, refusal: string) => boolean
  /** Show the text between two places of the shown file (0-based row and byte column) like a visual selection, null ends it. The cursor stays. */
  showPassage: (passage: { first: [number, number]; last: [number, number] } | null) => void
  /** Save the shown file's unsaved edits like `:w`, rejects with the reason when it could not. */
  saveUnsaved: () => Promise<void>
  /** Save every file opened in the session, before something ends it. Rejects with the reason when one could not be saved. */
  saveAll: () => Promise<void>
  /** Put Neovim's cursor on 1-based `line` and 0-based UTF-8 byte `column` of the file at `path`, switching to its buffer through `onPathChange` when Neovim shows another file. A refusal while the session is not open goes to `onNotice`. */
  reveal: (path: string, line: number, column?: number) => void
}

/**
 * One Neovim session over the files of a workbench: the shown file and every other file shown since, as hidden buffers.
 *
 * - The session starts with the first `path` and learns later ones through `open_file`, loading each from disk once
 * - While the session is stopped no newly shown file is read or opened, a restart does it
 * - `reveal` of a file that is not shown keeps its line and column until the owner's `path` reaches that file and Neovim took it
 * - A `:bnext` in Neovim reports the new buffer to `onPathChange`, the owner's `path` follows
 * - Saves go to the path Neovim names, over the base it names, one write at a time. The stored text, which may hold a merged change, becomes the synced one
 * - A file this device renames (`onFileMove`) or any device does (a change event with `moved_to`) is renamed in Neovim, unsaved edits stay
 * - A restart keeps the first file and the shown one, the other buffers are gone
 * - `:q` starts a fresh session behind `onClose`: a workbench whose window closed stays mounted and shows again when its file is opened
 * - Every change of an open file from outside Neovim (the agent, a terminal, another device) is read and, when it differs from its synced text, becomes that text and is pushed into Neovim, the backend merges it into unsaved edits
 * - Without a running session the change still becomes the synced text, which the rendered pane shows and a restart opens
 * - A file closed or renamed while it was read is not pushed
 * - A failed read is left to the file's next change
 */
export function useWorkbenchEditor({ path, enabled, onPathChange, onSaved, onClose, onSelection, onForwardSearch, onNotice }: WorkbenchEditorOptions): WorkbenchEditor {
  // The session is named after its first file for good, its Neovim buffer follows the file's renames
  const [sessionKey] = useState(path)
  const [startPath, setStartPath] = useState(path)
  const [synced, setSynced] = useState<ReadonlyMap<string, string>>(() => new Map())
  // The agent sync and the Neovim callbacks read the map between renders, so it lives in a ref as well
  const syncedRef = useRef(synced)
  const [loadError, setLoadError] = useState<FileLoadFailure | null>(null)
  // The path Neovim shows. Not state: it must be right before the owner's path catches up
  const shown = useRef(path)
  // The path Neovim showed before the latest `open_file`, back on screen when that file cannot load
  const shownBefore = useRef(path)
  const [restarts, setRestarts] = useState(0)
  // The line and column `reveal` asked for in a file the owner's path has not reached yet
  const pendingLine = useRef<{ path: string; line: number; column: number } | null>(null)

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

  const saveChain = useRef<Promise<unknown>>(Promise.resolve())
  const save = (text: string, savedPath: string, base: string) => {
    const run = saveChain.current.then(() => writeRootFile(savedPath, text, base))
    saveChain.current = run.catch(() => {})
    return run.then((answered) => {
      const stored = answered ?? text
      updateSynced((next) => { if (next.has(savedPath)) next.set(savedPath, stored) })
      onSaved?.(stored, savedPath)
      return stored
    })
  }

  const switchedTo = ({ path: target }: { path: string }) => {
    if (target === shown.current) return
    shown.current = target
    onPathChange(target)
  }

  const openFailed = ({ path: failedPath, message }: { path: string; message: string }) => {
    updateSynced((next) => { next.delete(failedPath) })
    onNotice(message)
    if (failedPath !== shown.current) return
    shown.current = shownBefore.current
    onPathChange(shown.current)
  }

  const startText = synced.get(startPath)
  const opening = enabled && startText !== undefined ? { key: sessionKey, path: startPath, filename: baseName(startPath), content: startText } : null
  /** Start over in a session that `restartSession` opens. */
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
  useFollowFiles([...synced.keys()], (changedPath) => { void pull(changedPath) })

  const send = (command: NeovimCommand, refusal: string) => {
    const taken = sendCommand(command)
    onNotice(taken ? null : refusal)
    return taken
  }

  const reveal = (target: string, line: number, column = 0) => {
    if (target !== shown.current) {
      pendingLine.current = { path: target, line, column }
      onPathChange(target)
      return
    }
    pendingLine.current = null
    send({ type: "open_file", path: target, line, column }, "Neovim is not ready, the line was not shown")
  }

  const openInEditor = useEffectEvent((target: string, spot: { line: number; column: number } | undefined) => sendCommand(spot === undefined ? { type: "open_file", path: target } : { type: "open_file", path: target, line: spot.line, column: spot.column }))
  const showShownAgain = useEffectEvent(() => onPathChange(shown.current))
  const reportOpen = useEffectEvent(onNotice)
  const isSessionStopped = editor.status.state === "stopped"
  // The owner's path moved on: load the file when Neovim has not got it yet, then show it.
  // Neovim answers `false` while its session is not yet there, the next try follows.
  // A stopped session takes nothing until a restart, so there is nothing to try
  useEffect(() => {
    if (pendingLine.current?.path !== path) pendingLine.current = null
    if (!enabled || isSessionStopped || path === shown.current) return
    let cancelled = false
    let timer: number | undefined
    // Kept across the tries, so the file is read once
    let loaded: string | undefined
    const attempt = async () => {
      if (loaded === undefined && !syncedRef.current.has(path)) {
        try {
          loaded = await loadFileViewerText(path)
        } catch (cause) {
          if (cancelled) return
          reportOpen(errorMessage(cause, `Could not open ${baseName(path)}`))
          showShownAgain()
          return
        }
      }
      if (cancelled) return
      // Read on every try: a line asked for while the session was not open waits for it too
      const spot = pendingLine.current?.path === path ? pendingLine.current : undefined
      if (!openInEditor(path, spot)) {
        timer = window.setTimeout(() => void attempt(), OPEN_RETRY_MS)
        return
      }
      pendingLine.current = null
      shownBefore.current = shown.current
      shown.current = path
      reportOpen(null)
      const text = loaded
      if (text !== undefined) updateSynced((next) => { next.set(path, text) })
    }
    void attempt()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [path, enabled, isSessionStopped, restarts, updateSynced])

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
    shownText: synced.get(path) ?? null,
    unsavedText: editor.unsaved.get(path) ?? null,
    editUnsaved: useCallback((next, base) => sendCommand({ type: "edit_content", content: next, base, path }), [sendCommand, path]),
    showPassage: useCallback((passage) => { sendCommand({ type: "show_passage", path, ...passage }) }, [sendCommand, path]),
    saveUnsaved: useCallback(() => saveBuffer(path), [saveBuffer, path]),
    saveAll: useCallback(async () => { await Promise.all([...new Set([...syncedRef.current.keys(), path])].map(saveBuffer)) }, [saveBuffer, path]),
    synced: syncedRef,
    refresh: pull,
    send,
    reveal,
  }
}
