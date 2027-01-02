// Full-screen editor of a canvas file, autosaved to that file. A file that is no readable canvas is never written.
// - After a save refused because the file changed elsewhere, only Ctrl+S or Ctrl+Enter replace the file
// - A drawing that could not be saved is kept in the browser and restored when the canvas is opened again
// - Another `path` is the same canvas renamed: the drawing stays and is saved there
"use client"

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { readUnsavedEdit, storeUnsavedEdit } from "@/lib/storage"
import { CanvasEditor } from "./CanvasEditor"
import { EditorShell } from "@/features/editor/EditorShell"
import { parseCanvasDoc, serializeCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { useTabActive } from "@/contexts/TabContext"
import { errorMessage, isModKey } from "@/lib/utils"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { ErrorText } from "@/components/ui/ErrorText"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { isFileGone, isRefusedOverStored, useRootFileDocument, type DocumentCodec } from "@/hooks/useRootFileDocument"
import { useDebouncedSave } from "@/hooks/useDebouncedSave"
import { writeRootFile } from "@/lib/client"
import { cancelInteraction } from "@/lib/perf"

const AUTOSAVE_DELAY_MS = 1000

const CANVAS_CODEC: DocumentCodec<CanvasDocument> = {
  parse: parseCanvasDoc,
  serialize: serializeCanvasDoc,
}

interface FileCanvasEditorProps {
  path: string
  slug: string
  onClose: () => void
}

export function FileCanvasEditor({ path, slug, onClose }: FileCanvasEditorProps) {
  // The kept copy this window wrote or restored: a save forgets no copy another window kept since
  const ownKeptText = useRef<string | null>(null)
  // A save can end after a rename, its kept copy then belongs to the new path
  const keptPath = useRef(path)
  useLayoutEffect(() => {
    const previousPath = keptPath.current
    if (previousPath === path) return
    keptPath.current = path
    const kept = readUnsavedEdit("file-canvas", previousPath)
    if (!kept) return
    storeUnsavedEdit("file-canvas", path, kept)
    storeUnsavedEdit("file-canvas", previousPath, null)
  }, [path])
  const keepDrawing = useCallback((base: string, text: string) => {
    storeUnsavedEdit("file-canvas", keptPath.current, { base, text })
    ownKeptText.current = text
  }, [])
  const write = useCallback(async (content: string, base: string) => {
    try {
      return await writeRootFile(path, content, base)
    } catch (error) {
      // Kept here, not in the editor's state: the save may fail after the editor closed
      keepDrawing(base, content)
      throw error
    }
  }, [path, keepDrawing])
  const { value: canvasDoc, loadError, reload, setValue, restoreEdit, persist, saved } = useRootFileDocument({
    path, codec: CANVAS_CODEC, write, blankWhenMissing: true, followsRename: true,
  })
  useEffect(() => {
    if (loadError) cancelInteraction("open_file")
  }, [loadError])

  const [saveError, setSaveError] = useState("")
  const isRefused = useRef(false)
  /** The kept copy stays based on the text from before the refusal. */
  const keepRefused = (doc: CanvasDocument) => {
    const base = readUnsavedEdit("file-canvas", path)?.base ?? ""
    keepDrawing(base, CANVAS_CODEC.serialize(doc))
  }
  const save = (doc: CanvasDocument, isRequested: boolean) => {
    if (isRefused.current && !isRequested) return keepRefused(doc)
    persist(doc, !isRequested).then(() => {
      const isOwnCopy = readUnsavedEdit("file-canvas", keptPath.current)?.text === ownKeptText.current
      if (isOwnCopy) storeUnsavedEdit("file-canvas", keptPath.current, null)
      isRefused.current = false
      setSaveError("")
    }, (cause: unknown) => {
      if (isRefusedOverStored(cause) || isFileGone(cause)) isRefused.current = true
      const takeover = isFileGone(cause) ? "." : ", Ctrl+S replaces the file with this canvas."
      const hint = isRefused.current ? ` Autosave has stopped${takeover}` : ""
      setSaveError(errorMessage(cause, "unknown error") + hint)
    })
  }
  const flush = useDebouncedSave(canvasDoc, save, AUTOSAVE_DELAY_MS)
  const isTabActive = useTabActive()
  const isOwnKeyTarget = useIsOwnKeyTarget()
  useEventListener("document", "keydown", (event) => {
    if (isTabActive && isModKey(event) && (event.key === "s" || event.key === "Enter")) {
      event.preventDefault()
      if (!loadError && isOwnKeyTarget(event.target)) flush(true)
    }
  })
  useEscapeLayer(onClose)

  const [hasRestoredDrawing, setRestoredDrawing] = useState(false)
  const isKeptCopyRead = useRef(false)
  useEffect(() => {
    const stored = saved()
    if (isKeptCopyRead.current || !canvasDoc || !stored) return
    isKeptCopyRead.current = true
    const kept = readUnsavedEdit("file-canvas", path)
    if (!kept) return
    if (kept.text === CANVAS_CODEC.serialize(stored)) return storeUnsavedEdit("file-canvas", path, null)
    ownKeptText.current = kept.text
    restoreEdit(CANVAS_CODEC.parse(kept.text), kept.base)
    // eslint-disable-next-line react-hooks/set-state-in-effect -- tells of the restore made here, after the commit of the file's text
    setRestoredDrawing(true)
  }, [path, canvasDoc, saved, restoreEdit])

  if (loadError) return <LoadFailure message="Failed to load this canvas, or it is not a valid canvas. Its stored content was left untouched." onRetry={reload} />

  if (!canvasDoc) return <LoadingPlaceholder />

  const restoreNotice = hasRestoredDrawing ? "Restored a drawing that had not been saved." : ""
  return (
    <EditorShell>
      <ErrorText className="pointer-events-none absolute inset-x-0 top-14 z-10 text-center">{saveError ? `Canvas not saved: ${saveError}` : restoreNotice}</ErrorText>
      <CanvasEditor doc={canvasDoc} onChange={setValue} slug={slug} docPath={path} />
    </EditorShell>
  )
}
