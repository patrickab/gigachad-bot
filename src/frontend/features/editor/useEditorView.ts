// How a text document opens in the editor, as text or as rendered preview, and how links in the preview open files.
"use client"

import { useState, type MouseEvent } from "react"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { fileContentOf } from "@/lib/domain/fileContent"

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

/** Edit or preview mode, chosen for each document when its content first loads. */
export function useEditorView(path: string, content: string | null) {
  const [view, setView] = useState<EditorView>(() => path.endsWith(".plot.json") ? "preview" : "edit")
  const readyPath = content !== null ? path : null
  useResetOnChange(readyPath, (ready) => {
    if (ready !== null) setView(isToolArtifact(ready, content!) ? "preview" : "edit")
  })
  return [view, setView] as const
}
