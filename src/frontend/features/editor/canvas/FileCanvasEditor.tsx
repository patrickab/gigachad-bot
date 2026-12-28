// Full-screen editor of a canvas file, autosaved to that file. A file that is no readable canvas is never written.
// - After a save refused because the file changed elsewhere, only Ctrl+S or Ctrl+Enter replace the file
// - A drawing that could not be saved is kept in the browser and restored when the canvas is opened again
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { readUnsavedEdit, storeUnsavedEdit } from "@/lib/storage"
import { CanvasEditor } from "./CanvasEditor"
import { EditorShell } from "@/features/editor/EditorShell"
import { parseCanvasDoc, serializeCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { baseName } from "@/lib/paths"
import { useDisplayName } from "@/contexts/ProjectContext"
import { useTabActive } from "@/contexts/TabContext"
import { errorMessage, isModKey } from "@/lib/utils"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { useModeLabel } from "@/hooks/useModeLabel"
import { ErrorText } from "@/components/ui/ErrorText"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { isRefusedOverStored, useRootFileDocument, type DocumentCodec } from "@/hooks/useRootFileDocument"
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
  onModeLabel?: (label: string) => void
}

export function FileCanvasEditor({ path, slug, onClose, onModeLabel }: FileCanvasEditorProps) {
  // The kept copy this window wrote or restored: a save forgets no copy another window kept since
  const ownKeptText = useRef<string | null>(null)
  const keepDrawing = useCallback((base: string, text: string) => {
    storeUnsavedEdit("file-canvas", path, { base, text })
    ownKeptText.current = text
  }, [path])
  const write = useCallback(async (content: string, base?: string) => {
    try {
      return await writeRootFile(path, content, base)
    } catch (error) {
      // Kept here, not in the editor's state: the save may fail after the editor closed
      keepDrawing(base ?? "", content)
      throw error
    }
  }, [path, keepDrawing])
  const { value: canvasDoc, loadError, reload, setValue, restoreEdit, persist, saved } = useRootFileDocument({
    path, codec: CANVAS_CODEC, write, blankWhenMissing: true,
  })
  useEffect(() => { reload() }, [reload])
  useEffect(() => {
    if (loadError) cancelInteraction("open_file")
  }, [loadError])
  const shownName = useDisplayName()(slug, path) ?? baseName(path)
  useModeLabel(shownName, true, onModeLabel)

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
      const isOwnCopy = readUnsavedEdit("file-canvas", path)?.text === ownKeptText.current
      if (isOwnCopy) storeUnsavedEdit("file-canvas", path, null)
      isRefused.current = false
      setSaveError("")
    }, (cause: unknown) => {
      if (isRefusedOverStored(cause)) isRefused.current = true
      const hint = isRefused.current ? " Autosave has stopped, Ctrl+S replaces the file with this canvas." : ""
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
