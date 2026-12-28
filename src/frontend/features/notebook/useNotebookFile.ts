// Loads, saves and follows one notebook file, with debounced saves of the editor's shared model.
// - A save refused over a change made elsewhere is retried only after that change was merged into the bound model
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

/** Quiet time after the last model change before it is saved. */
export const NOTEBOOK_SAVE_DELAY_MS = 800
/** Longest a changed model waits for that quiet, so a cell streaming output keeps saving. */
export const NOTEBOOK_SAVE_MAX_WAIT_MS = 5000

/** The notebook as last read from or written to the disk. */
interface DiskState {
  /** Its text. */
  text: string
  /** Parsed as stored, with its lists of lines and key order, the style a save keeps. */
  original: NotebookContent
  /** The same with text rejoined, what a merge starts from. */
  base: NotebookContent
  /** `normalizeNotebook` of it, for comparisons. */
  norm: string
}

interface ModelSave {
  model: SharedNotebookLike
  /** What the model last merged of the file, set once the file changed after the model was released. */
  lastMerged: DiskState | null
}

function diskStateOf(text: string): DiskState {
  const original = parseNotebook(text)
  return { text, original, base: rejoinNotebook(original), norm: normalizeNotebook(original, original) }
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
  if (normalizeNotebook(content, saved.original) === saved.norm) return null
  return diskStateOf(serializeNotebook(content, saved.original))
}

/**
 * Load, save and follow one notebook file. The notebook editor owns the content once it runs: `initial` is for its first render only.
 *
 * - `initial` is the file's notebook with text as strings, null while loading. A blank file loads as an empty notebook, any other file that does not parse sets `error`
 * - `bindModel` gives the hook the editor's shared model (`null` when it goes away, which saves what is pending). Changes to it save after `NOTEBOOK_SAVE_DELAY_MS` of quiet,
 *   in the file's own style, and a save that would not change the file does not write
 * - `save` writes at once (Ctrl+S, Neovim) and resolves false when that failed. A failed save of either kind sets `saveError` until the next one succeeds
 * - Changes written on disk by anyone else are merged into the bound model (`applyIncomingNotebook`), this hook's own writes are ignored when they echo back
 * - A save the store refuses, because the file changed first, merges that change into the bound model and saves the result
 * - The last save of a model that went away fails when the file changed after that and holds something else than the model last merged
 * - A change on disk that cannot be read sets `saveError` too, and nothing is saved until a read succeeds: the next save tries one first
 * - A new `path` (rename) moves the reads and writes to it without a reload. `reload` retries a failed load
 */
export function useNotebookFile(path: string) {
  const write = useCallback((text: string, base: string) => writeRootFile(path, text, base), [path])
  const modelRef = useRef<SharedNotebookLike | null>(null)
  const runningSaves = useRef(new Set<ModelSave>())
  const file = useRootFileDocument({
    path,
    codec: NOTEBOOK_CODEC,
    write,
    blankWhenMissing: false,
    followsRename: true,
    onFollowed: (incoming, _path, replaced) => {
      const model = modelRef.current
      for (const running of runningSaves.current) {
        if (running.model !== model) running.lastMerged ??= replaced
      }
      if (!model || model.isDisposed || !replaced) return
      if (incoming.norm !== replaced.norm) applyIncomingNotebook(model, replaced.base, incoming.base)
    },
  })
  // What the callbacks below call is read at the time, a rename gives them new functions without giving the model new ones.
  const latest = useRef(file)
  useEffect(() => { latest.current = file })

  // The model the editor was created from: what a model bound after a disk change must catch up with.
  const [initial, setInitial] = useState<NotebookContent | null>(null)
  if (initial === null && file.value) setInitial(file.value.base)
  const initialRef = useRef(initial)
  useEffect(() => { initialRef.current = initial })

  const persistModel = useCallback(async (model: SharedNotebookLike) => {
    const running: ModelSave = { model, lastMerged: null }
    const persist = () => latest.current.persistFrom((saved) => {
      const next = savedModel(model, saved)
      const hasMissedChange = running.lastMerged !== null && running.lastMerged.norm !== saved?.norm
      if (next && hasMissedChange) throw new Error("The notebook changed on disk, so nothing was saved")
      return next
    })
    runningSaves.current.add(running)
    try {
      if (latest.current.loadError) await latest.current.reload()
      await persist().catch((error) => {
        if (!isRefusedOverStored(error)) throw error
        return persist()
      })
    } finally {
      runningSaves.current.delete(running)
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

    // The file may have changed between the load and this model: catch up with it
    const saved = latest.current.saved()
    const shown = initialRef.current
    if (saved && shown && normalizeNotebook(shown, shown) !== saved.norm) applyIncomingNotebook(model, shown, saved.base)

    const onUpdate = () => schedule(() => { void runSave(model) })
    model.ydoc.on("update", onUpdate)
    detachRef.current = () => model.ydoc.off("update", onUpdate)
  }, [flush, schedule, runSave])

  // The tab closing saves what is pending. The model stays bound, a dev-mode remount keeps it and a disposed one stops sending changes
  useEffect(() => () => flush(), [flush])

  const readFailure = file.loadError && LOAD_FAILURES[file.loadError]
  // An open notebook stays shown when a later read fails: taking it away would lose its unsaved changes
  const isOpen = initial !== null
  return {
    initial,
    error: isOpen ? null : readFailure,
    saveError: saveFailure || (isOpen ? readFailure : null),
    bindModel,
    save,
    reload: file.reload,
  }
}
