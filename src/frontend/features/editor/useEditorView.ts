// How a text document opens in the editor, as text or as rendered preview, and how links in the preview open files.
"use client"

import { useState, type MouseEvent } from "react"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { fileContentOf } from "@/lib/domain/fileContent"
import { kindOf } from "@/lib/paths"

export type EditorView = "edit" | "preview"

/** Whether the document is a plot, mind map or diagram a tool made, which opens rendered. */
export function isToolArtifact(path: string, content: string): boolean {
  const { kind } = fileContentOf(path, content)
  return kind === "plot" || kind === "brokenPlot" || kind === "diagram"
}

/** A click on a rendered `#file:<path>` link hands `<path>` to `onNavigate` instead of changing the URL hash. */
export function followFileLink(event: MouseEvent, onNavigate: ((path: string) => void) | undefined): void {
  const href = (event.target as HTMLElement).closest("a")?.getAttribute("href")
  if (!href?.startsWith("#file:")) return
  event.preventDefault()
  onNavigate?.(decodeURIComponent(href.slice("#file:".length)))
}

/** Edit or preview mode, chosen when the document's content first loads. A new `path` is the same document renamed. */
export function useEditorView(path: string, content: string | null) {
  const [view, setView] = useState<EditorView>(() => kindOf(path) === "plot" ? "preview" : "edit")
  useResetOnChange(content !== null, () => {
    if (content !== null) setView(isToolArtifact(path, content) ? "preview" : "edit")
  })
  return [view, setView] as const
}
