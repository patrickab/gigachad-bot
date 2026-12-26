// The workbench's "Insert" control: a saved plot or diagram goes below Neovim's cursor, or into the image placeholder of its line.
// - Inserts nothing once another document is shown: Neovim would write it into that one
// - A plot is stored in `imgs/` beside the document as a still image; a diagram goes into Markdown as its text, into LaTeX as such an image
"use client"

import { useEffect, useRef } from "react"
import { storeDiagramImage, storePlotImage } from "@/features/editor/clipboardPaste"
import { InsertVisual, loadDiagram } from "@/features/editor/InsertVisual"
import { visualTitle } from "@/components/content/visualFiles"
import { workbenchKindOf } from "@/lib/domain/workbench"
import { baseName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import type { StoredImage } from "@/lib/domain/latex"
import type { NeovimCommand } from "@/features/editor/neovimProtocol"
import type { ReportNotice } from "./useWorkbenchNotice"
import type { WorkbenchEditorActions } from "./Workbench"

export function InsertIntoDocument({ path, projectSlug, editor, onNotice }: {
  path: string
  /** The project whose saved visuals are offered beside the global ones, null for a file outside any. */
  projectSlug: string | null
  editor: WorkbenchEditorActions
  onNotice: ReportNotice
}) {
  const shownPathRef = useRef<string | null>(path)
  useEffect(() => {
    shownPathRef.current = path
    return () => { shownPathRef.current = null }
  }, [path])

  const insert = (command: NeovimCommand) => {
    if (shownPathRef.current !== path) {
      onNotice("insert", "Another document was opened, nothing was inserted")
      return
    }
    if (editor.send(command, "Neovim is not ready, nothing was inserted")) editor.focus()
  }
  const insertImage = ({ placeholder_path, reference }: StoredImage) => insert({ type: "insert_image", path: placeholder_path, reference })
  return <InsertVisual
    projectSlug={projectSlug}
    onPlot={async (plot) => insertImage(await storePlotImage(path, plot))}
    onDiagram={async (diagram) => {
      const fence = await loadDiagram(diagram)
      if (workbenchKindOf(path) === "markdown") insert({ type: "insert_lines", text: fence })
      else insertImage(await storeDiagramImage(path, visualTitle(baseName(diagram)), fence))
    }}
    onError={(cause) => onNotice("insert", errorMessage(cause, "Could not insert"))}
  />
}
