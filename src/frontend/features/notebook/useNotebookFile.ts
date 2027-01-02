// Loads one notebook file, saves the editor's changes to it and merges changes made elsewhere into the open notebook.
// Once the editor is closed, an app-wide message offers what the last save could not store.
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { offerLostText } from "@/components/ui/ReplacedTexts"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useDebouncedCall } from "@/hooks/useDebouncedSave"
import { isFileGone, isRefusedOverStored, useRootFileDocument, type DocumentCodec, type FileLoadFailure } from "@/hooks/useRootFileDocument"
import { writeRootFile } from "@/lib/client"
import {
  applyIncomingNotebook,
  lostCellTexts,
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

interface ModelSave {
  model: SharedNotebookLike
  /** What the model last merged of the file, set once the file changed after the model was released. */
  lastMerged: DiskState | null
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

/** `lostCellTexts` as the one text a message offers. */
const lostText = (...notebooks: Parameters<typeof lostCellTexts>) => lostCellTexts(...notebooks).join("\n\n")

/**
 * Load, save and follow the notebook file at `path`. A new `path` is a rename and does not reload.
 *
 * - `initial`: the notebook to create the editor from, null while loading. Later changes only reach the bound model
 * - `bindModel`: hands over the editor's model, whose changes are then saved by themselves, or null when it goes away
 * - `save`: writes at once, resolves false when that failed
 * - `isRefusedAsGone`: whether the last failed save was refused because the file is gone
 * - Unmounting saves what is not stored yet. Typed text that is lost then is offered in a message of `ReplacedTexts`
 */
export function useNotebookFile(path: string) {
  const write = useCallback((text: string, base: string) => writeRootFile(path, text, base), [path])
  const modelRef = useRef<SharedNotebookLike | null>(null)
  const runningSaves = useRef(new Set<ModelSave>())
  const isClosed = useRef(false)
  const hasFailedSave = useRef(false)
  const isLastFailureGone = useRef(false)
  const file = useRootFileDocument({
    path,
    codec: NOTEBOOK_CODEC,
    write,
    blankWhenMissing: false,
    followsRename: true,
    onFollowed: (incoming, followedPath, replaced) => {
      const model = modelRef.current
      for (const running of runningSaves.current) {
        if (running.model !== model) running.lastMerged ??= replaced
      }
      if (!model || model.isDisposed || !replaced) return
      if (incoming.normalized === replaced.normalized) return
      const edited = notebookOf(model)
      applyIncomingNotebook(model, replaced.base, incoming.base)
      if (!isClosed.current) return
      const dropped = lostText(replaced.base, edited, notebookOf(model))
      if (dropped) offerLostText(followedPath, dropped, "replaced")
    },
  })
  // A rename gives new functions, which the callbacks of the bound model must reach
  const latest = useRef({ ...file, path })
  useEffect(() => { latest.current = { ...file, path } })

  const [initial, setInitial] = useState<NotebookContent | null>(null)
  if (initial === null && file.value) setInitial(file.value.base)
  const initialRef = useRef(initial)
  useEffect(() => { initialRef.current = initial })

  const { schedule, flush, cancel, isPending } = useDebouncedCall(NOTEBOOK_SAVE_DELAY_MS, NOTEBOOK_SAVE_MAX_WAIT_MS)

  /** Offer what the closed editor's `failed` save left unsaved, unless another save of the same model may still store it. */
  const reportUnsaved = useCallback((failed: ModelSave) => {
    const isRunning = [...runningSaves.current].some((running) => running.model === failed.model)
    // Only the bound model's changes are scheduled: `bindModel` flushes before it changes models
    const isScheduled = failed.model === modelRef.current && isPending()
    const saved = latest.current.saved()
    if (!isClosed.current || isRunning || isScheduled || !saved) return
    const base = failed.lastMerged ?? saved
    offerLostText(latest.current.path, lostText(base.base, notebookOf(failed.model), saved.base), "unsaved")
  }, [isPending])

  const persistModel = useCallback(async (model: SharedNotebookLike) => {
    const running: ModelSave = { model, lastMerged: null }
    const persist = () => latest.current.persistFrom((saved) => {
      const next = savedModel(model, saved)
      const hasMissedChange = running.lastMerged !== null && running.lastMerged.normalized !== saved?.normalized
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
      runningSaves.current.delete(running)
      hasFailedSave.current = false
    } catch (error) {
      runningSaves.current.delete(running)
      hasFailedSave.current = true
      isLastFailureGone.current = isFileGone(error)
      reportUnsaved(running)
      throw error
    }
  }, [reportUnsaved])
  const { run: runSave, error: saveFailure } = useAsyncAction(persistModel, "Save failed")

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

  // The model stays bound: React's development remount keeps it
  useEffect(() => {
    isClosed.current = false
    return () => {
      isClosed.current = true
      if (hasFailedSave.current) void save()
      else flush()
    }
  }, [flush, save])

  const isRefusedAsGone = useCallback(() => isLastFailureGone.current, [])

  const readFailure = file.loadError && LOAD_FAILURES[file.loadError]
  // An open notebook stays shown when a later read fails: taking it away would lose its unsaved changes
  const isOpen = initial !== null
  return {
    initial,
    error: isOpen ? null : readFailure,
    saveError: saveFailure || (isOpen ? readFailure : null),
    bindModel,
    save,
    isRefusedAsGone,
    reload: file.reload,
  }
}
