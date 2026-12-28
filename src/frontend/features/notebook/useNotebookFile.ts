// Loads one notebook file, saves the editor's changes to it and merges changes made elsewhere into the open notebook.
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useDebouncedCall } from "@/hooks/useDebouncedSave"
import { isRefusedOverStored, useRootFileDocument, type DocumentCodec, type FileLoadFailure } from "@/hooks/useRootFileDocument"
import { writeRootFile } from "@/lib/client"
import {
  applyIncomingNotebook,
  normalizeNotebook,
  notebookOf,
  parseNotebook,
  rejoinNotebook,
  serializeNotebook,
  type NotebookContent,
  type SharedNotebookLike,
} from "./notebookSync"

/** Quiet time after the last change before it is saved. */
export const NOTEBOOK_SAVE_DELAY_MS = 800
/** Longest a change waits for that quiet, so a cell streaming output keeps saving. */
export const NOTEBOOK_SAVE_MAX_WAIT_MS = 5000

/** The notebook as last read from or written to the disk. */
interface DiskState {
  text: string
  /** Parsed as stored, whose style a save keeps. */
  original: NotebookContent
  /** The same with its text as strings. */
  base: NotebookContent
  normalized: string
}

function diskStateOf(text: string): DiskState {
  const original = parseNotebook(text)
  return { text, original, base: rejoinNotebook(original), normalized: normalizeNotebook(original, original) }
}

const NOTEBOOK_CODEC: DocumentCodec<DiskState> = { parse: diskStateOf, serialize: (state) => state.text }

const LOAD_FAILURES: Record<FileLoadFailure, string> = {
  forbidden: "This notebook is outside the folders the app may read.",
  missing: "This notebook no longer exists.",
  binary: "This is not a text file, so it cannot be opened as a notebook.",
  failed: "Failed to load this notebook, or it is not a valid notebook. Its stored content was left untouched.",
}

/** The disk state after saving `model` over `saved`, null when the file already holds what the model does. */
function savedModel(model: SharedNotebookLike, saved: DiskState | null): DiskState | null {
  if (!saved || model.isDisposed) return null
  const content = notebookOf(model)
  if (normalizeNotebook(content, saved.original) === saved.normalized) return null
  return diskStateOf(serializeNotebook(content, saved.original))
}

/**
 * Load, save and follow the notebook file at `path`. A new `path` is a rename and does not reload.
 *
 * - `initial`: the notebook to create the editor from, null while loading. Later changes only reach the bound model
 * - `bindModel`: hands over the editor's model, whose changes are then saved by themselves, or null when it goes away
 * - `save`: writes at once, resolves false when that failed
 */
export function useNotebookFile(path: string) {
  const write = useCallback((text: string, base?: string) => writeRootFile(path, text, base), [path])
  const modelRef = useRef<SharedNotebookLike | null>(null)
  const file = useRootFileDocument({
    path,
    codec: NOTEBOOK_CODEC,
    write,
    blankWhenMissing: false,
    onFollowed: (text, _changed, replaced) => {
      const model = modelRef.current
      if (!model || model.isDisposed || !replaced) return
      let incoming: DiskState
      try {
        incoming = diskStateOf(text)
      } catch {
        // Half written: the write that finishes it reports again
        return
      }
      if (incoming.normalized !== replaced.normalized) applyIncomingNotebook(model, replaced.base, incoming.base)
    },
  })
  // A rename gives new functions, which the callbacks of the bound model must reach
  const latest = useRef(file)
  useEffect(() => { latest.current = file })

  const [initial, setInitial] = useState<NotebookContent | null>(null)
  if (initial === null && file.value) setInitial(file.value.base)
  const initialRef = useRef(initial)
  useEffect(() => { initialRef.current = initial })

  const persistModel = useCallback(async (model: SharedNotebookLike) => {
    const persist = () => latest.current.persistFrom((saved) => savedModel(model, saved))
    try {
      await persist()
    } catch (error) {
      // The refusing change was merged into the bound model only: saving any other would overwrite it
      if (!isRefusedOverStored(error) || modelRef.current !== model) throw error
      await persist()
    }
  }, [])
  const { run: runSave, error: saveFailure } = useAsyncAction(persistModel, "Save failed")
  const { schedule, flush, cancel } = useDebouncedCall(NOTEBOOK_SAVE_DELAY_MS, NOTEBOOK_SAVE_MAX_WAIT_MS)

  const save = useCallback(async () => {
    cancel()
    const model = modelRef.current
    return model ? runSave(model) : true
  }, [cancel, runSave])

  const detachRef = useRef<(() => void) | null>(null)
  const bindModel = useCallback((model: SharedNotebookLike | null) => {
    if (modelRef.current === model) return
    flush()
    detachRef.current?.()
    detachRef.current = null
    modelRef.current = model
    if (!model) return

    // The file may have changed since the editor was created
    const saved = latest.current.saved()
    const shown = initialRef.current
    if (saved && shown && normalizeNotebook(shown, shown) !== saved.normalized) applyIncomingNotebook(model, shown, saved.base)

    const onUpdate = () => schedule(() => { void runSave(model) })
    model.ydoc.on("update", onUpdate)
    detachRef.current = () => model.ydoc.off("update", onUpdate)
  }, [flush, schedule, runSave])

  const reloadRef = useRef(file.reload)
  useEffect(() => { reloadRef.current = file.reload })
  // Once: a rename gives `reload` a new path, which must not read the file again.
  useEffect(() => { reloadRef.current() }, [])

  // The model stays bound: React's development remount keeps it
  useEffect(() => () => flush(), [flush])

  return {
    initial,
    error: file.loadError && LOAD_FAILURES[file.loadError],
    saveError: saveFailure || null,
    bindModel,
    save,
    reload: file.reload,
  }
}
