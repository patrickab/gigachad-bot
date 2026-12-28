// Picks the viewer or editor of a document by its path.
"use client"

import { LazyCanvasDocumentEditor, LazyFileCanvasEditor } from "@/features/editor/canvas/LazyCanvas"
import { ArchitectureSourceEditor, TextDocumentEditor, type DocumentEditorProps } from "./TextDocumentEditor"
import { RawFileView } from "./RawFileView"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { isArchitecturePath } from "@/lib/domain/architecturePaths"
import { kindOf } from "@/lib/paths"

function ImageDocument({ path, onClose }: Pick<DocumentEditorProps, "path" | "onClose">) {
  useEscapeLayer(onClose)
  return <div className="flex h-full flex-col bg-paper"><RawFileView path={path} kind="image" /></div>
}

/** Show the document at `path` in its viewer or editor. Notebooks have a view of their own, `NotebookWorkbench`. */
export function DocumentEditor(props: DocumentEditorProps) {
  if (kindOf(props.path) === "image") return <ImageDocument path={props.path} onClose={props.onClose} />
  // Keyed by path: beside the document an editor holds state of its one file, such as a save error or an edit not yet written
  if (isArchitecturePath(props.path)) return <ArchitectureSourceEditor key={props.path} {...props} />
  // A canvas on disk is a file, whoever lists it: the collaborative store only serves stored keys
  if (props.path.endsWith(".canvas")) return props.path.startsWith("/") ? <LazyFileCanvasEditor key={props.path} {...props} /> : <LazyCanvasDocumentEditor {...props} />
  return <TextDocumentEditor key={props.path} {...props} />
}
