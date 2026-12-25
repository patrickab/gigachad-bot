// Picks the viewer or editor of a document by its path.
// - Editors that save whole files are keyed by path: one kept across a path change would save its text or drawing into the other file
"use client"

import { LazyCanvasDocumentEditor, LazyFileCanvasEditor } from "@/features/editor/canvas/LazyCanvas"
import { ArchitectureSourceEditor, TextDocumentEditor, type DocumentEditorProps } from "./TextDocumentEditor"
import { RawFileView } from "./RawFileView"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { isArchitecturePath } from "@/lib/domain/architecturePaths"
import { kindOf } from "@/lib/paths"

/** An image file as itself, from its raw URL: read-only, shrunk to fit the pane and never enlarged. */
function ImageDocument({ path, onClose }: Pick<DocumentEditorProps, "path" | "onClose">) {
  useEscapeLayer(onClose)
  return <div className="flex h-full flex-col bg-paper"><RawFileView path={path} kind="image" /></div>
}

/** Route a document path to its viewer or editor: image, architecture source, canvas (file-root or collaborative), or text. Notebooks open in the tab's `NotebookWorkbench`. */
export function DocumentEditor(props: DocumentEditorProps) {
  if (kindOf(props.path) === "image") return <ImageDocument path={props.path} onClose={props.onClose} />
  if (isArchitecturePath(props.path)) return <ArchitectureSourceEditor key={props.path} {...props} />
  // A canvas on disk is a file, whoever lists it: the collaborative store only serves stored keys
  if (props.path.endsWith(".canvas")) return props.path.startsWith("/") ? <LazyFileCanvasEditor key={props.path} {...props} /> : <LazyCanvasDocumentEditor {...props} />
  return <TextDocumentEditor key={props.path} {...props} />
}
