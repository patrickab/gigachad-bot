// Full-screen editor of a file-root canvas: loads through the file viewer and autosaves to the same file.
"use client"

import { useCallback, useEffect } from "react"
import { CanvasEditor } from "./CanvasEditor"
import { EditorShell } from "@/features/editor/EditorShell"
import { emptyCanvasDoc, parseCanvasDoc, serializeCanvasDoc, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { baseName } from "@/lib/paths"
import { useDisplayName } from "@/contexts/ProjectContext"
import { isModKey } from "@/lib/utils"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { useModeLabel } from "@/hooks/useModeLabel"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { useRootFileDocument, type DocumentCodec } from "@/hooks/useRootFileDocument"
import { useDebouncedSave } from "@/hooks/useDebouncedSave"
import { writeRootFile } from "@/lib/client"

const AUTOSAVE_DELAY_MS = 1000

const CANVAS_CODEC: DocumentCodec<CanvasDocument> = {
  parse: (text) => text.trim() ? parseCanvasDoc(text) : emptyCanvasDoc(),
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
  const write = useCallback((content: string) => writeRootFile(path, content), [path])
  // A confirmed-missing document legitimately starts blank.
  const { value: canvasDoc, loadError, reload, setValue, persist } = useRootFileDocument({
    path, codec: CANVAS_CODEC, write, blankWhenMissing: true,
  })
  useEffect(() => { reload() }, [reload])
  const shownName = useDisplayName()(slug, path) ?? baseName(path)
  useModeLabel(shownName, true, onModeLabel)

  // Autosave once the canvas has been quiet for a second; a forced save also writes unchanged text.
  const flush = useDebouncedSave(canvasDoc, (doc, force) => { persist(doc, !force).catch(() => {}) }, AUTOSAVE_DELAY_MS)
  useEventListener("document", "keydown", (event) => {
    if (isModKey(event) && (event.key === "s" || event.key === "Enter")) {
      event.preventDefault()
      flush(true)
    }
  })
  useEscapeLayer(onClose)

  if (loadError) return <LoadFailure message="Failed to load this document. Its stored content was left untouched." onRetry={reload} />

  if (!canvasDoc) return <LoadingPlaceholder />

  return (
    <EditorShell>
      <CanvasEditor doc={canvasDoc} onChange={setValue} slug={slug} docPath={path} />
    </EditorShell>
  )
}
