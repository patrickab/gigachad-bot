// Full-screen editor of a canvas stored in the database, synced live.
"use client"

import { CollaborativeCanvasEditor } from "./CanvasEditor"
import type { DocumentEditorProps } from "@/features/editor/TextDocumentEditor"
import { canvasEndpoint } from "@/lib/client"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"

export function CanvasDocumentEditor({ path, slug, onClose }: DocumentEditorProps) {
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
