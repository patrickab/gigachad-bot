// Full-screen editor of a database-stored canvas, over its collaboration in `CanvasEditor.tsx`.
"use client"

import { CollaborativeCanvasEditor } from "./CanvasEditor"
import type { DocumentEditorProps } from "@/features/editor/TextDocumentEditor"
import { canvasEndpoint } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { useDisplayName } from "@/contexts/ProjectContext"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useModeLabel } from "@/hooks/useModeLabel"

/** Database canvas: its collaboration owns loading and saving. */
export function CanvasDocumentEditor({ path, slug, onClose, onModeLabel }: DocumentEditorProps) {
  const shownName = useDisplayName()(slug, path) ?? baseName(path)

  useModeLabel(shownName, true, onModeLabel)

  useEscapeLayer(onClose)

  return (
    <CollaborativeCanvasEditor
      endpoint={canvasEndpoint(path)}
      slug={slug}
      docPath={path}
      className="absolute inset-0 z-30 bg-paper"
      loadFailureMessage="Failed to load this canvas. Its stored content was left untouched."
      loadStateSize="panel"
    />
  )
}
