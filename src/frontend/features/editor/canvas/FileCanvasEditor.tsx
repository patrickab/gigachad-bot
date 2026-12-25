// Full-screen editor of a file-root canvas: loads through the file viewer and autosaves to the same file.
// - A file that is no readable canvas is refused with a message and never written, an empty one is a new canvas
// - A failed save is told above the canvas until one succeeds; the next edit, Ctrl+S and closing save again
// - A save refused because the file changed elsewhere stops autosave and the save on closing: only Ctrl+S or
//   Ctrl+Enter, taken while the tab is in front, replace the file
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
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

/** Full-screen overlay for a file-root canvas: loads through the file viewer, autosaves to the same file. */
export function FileCanvasEditor({ path, slug, onClose, onModeLabel }: FileCanvasEditorProps) {
  const write = useCallback((content: string, base?: string) => writeRootFile(path, content, base), [path])
  // A confirmed-missing document legitimately starts blank.
  const { value: canvasDoc, loadError, reload, setValue, persist } = useRootFileDocument({
    path, codec: CANVAS_CODEC, write, blankWhenMissing: true,
  })
  useEffect(() => { reload() }, [reload])
  const shownName = useDisplayName()(slug, path) ?? baseName(path)
  useModeLabel(shownName, true, onModeLabel)

  const [saveError, setSaveError] = useState("")
  const isRefused = useRef(false)
  const save = (doc: CanvasDocument, isRequested: boolean) => {
    if (isRefused.current && !isRequested) return
    persist(doc, !isRequested).then(() => {
      isRefused.current = false
      setSaveError("")
    }, (cause: unknown) => {
      if (isRefusedOverStored(cause)) isRefused.current = true
      const hint = isRefused.current ? " Autosave has stopped, Ctrl+S replaces the file with this canvas." : ""
      setSaveError(errorMessage(cause, "unknown error") + hint)
    })
  }
  // Autosave once the canvas has been quiet for a second; a requested save also writes unchanged text.
  const flush = useDebouncedSave(canvasDoc, save, AUTOSAVE_DELAY_MS)
  const isTabActive = useTabActive()
  useEventListener("document", "keydown", (event) => {
    if (isTabActive && isModKey(event) && (event.key === "s" || event.key === "Enter")) {
      event.preventDefault()
      if (!loadError) flush(true)
    }
  })
  useEscapeLayer(onClose)

  if (loadError) return <LoadFailure message="Failed to load this canvas, or it is not a valid canvas. Its stored content was left untouched." onRetry={reload} />

  if (!canvasDoc) return <LoadingPlaceholder />

  return (
    <EditorShell>
      <ErrorText className="pointer-events-none absolute inset-x-0 top-14 z-10 text-center">{saveError && `Canvas not saved: ${saveError}`}</ErrorText>
      <CanvasEditor doc={canvasDoc} onChange={setValue} slug={slug} docPath={path} />
    </EditorShell>
  )
}
