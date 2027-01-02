// Picks the viewer or editor of a document by its path, and keeps the editor of a text or a canvas on disk while the document is renamed.
"use client"

import type { ReactElement } from "react"
import { LazyCanvasDocumentEditor, LazyFileCanvasEditor } from "@/features/editor/canvas/LazyCanvas"
import { ArchitectureSourceEditor, TextDocumentEditor, type DocumentEditorProps } from "./TextDocumentEditor"
import { LazyAnnotatedPdfViewer } from "./pdf/LazyAnnotatedPdfViewer"
import { RawFileView } from "./RawFileView"
import { useEditorPath } from "@/hooks/useEditorPath"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { isDiskPath, kindOf } from "@/lib/paths"

function ImageDocument({ path, onClose }: Pick<DocumentEditorProps, "path" | "onClose">) {
  useEscapeLayer(onClose)
  return <div className="flex h-full flex-col bg-paper"><RawFileView path={path} kind="image" /></div>
}

/** Show the document at `path` in its viewer or editor. A notebook shows as text here, its own view is `NotebookWorkbench`. */
export function DocumentEditor(props: DocumentEditorProps): ReactElement {
  const { generation } = useEditorPath(props.path)
  // Keyed by file: beside the document an editor holds state of its one file, such as a save error or an edit not yet written
  switch (kindOf(props.path)) {
    case "image": return <ImageDocument path={props.path} onClose={props.onClose} />
    case "pdf": return <LazyAnnotatedPdfViewer key={props.path} path={props.path} />
    case "architecture": return <ArchitectureSourceEditor key={generation} {...props} />
    // A canvas on disk is a file, whoever lists it: the collaborative store only serves stored keys
    case "canvas": return isDiskPath(props.path) ? <LazyFileCanvasEditor key={generation} {...props} /> : <LazyCanvasDocumentEditor {...props} />
    case "markdown": case "plot": case "notebook": case "text": return <TextDocumentEditor key={generation} {...props} />
  }
}
