// Mounts the notebook editor, loaded on demand, and keeps it through a rename of the file.
"use client"

import dynamic from "next/dynamic"
import { useEffect, useState } from "react"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import type { NotebookTextStore } from "./notebookTextStore"
import { onFileMove, type FileMove } from "@/lib/client"
import { platform } from "@/lib/platform"

// The notebook libraries touch `document` while they load
const NotebookEditor = dynamic(() => import("./NotebookEditor").then((module) => module.NotebookEditor), { ssr: false, loading: () => <LoadingPlaceholder /> })

/** The file a notebook tab shows: `generation` counts the other files opened in the tab, a rename keeps it. */
export interface EditorPath {
  path: string
  generation: number
}

/** Tells whether a new `path` is the shown file renamed or another file. */
export function useEditorPath(path: string): EditorPath {
  const [current, setCurrent] = useState({ path, generation: 0 })
  const [moves, setMoves] = useState<FileMove[]>([])
  useEffect(() => onFileMove((move) => setMoves((seen) => [...seen.slice(-19), move])), [])
  if (path !== current.path) {
    const renamed = moves.some((move) => move.from === current.path && move.to === path)
    setCurrent({ path, generation: renamed ? current.generation : current.generation + 1 })
  }
  return current
}

/** The editor of the notebook `editor` (from `useEditorPath`), a fresh one for another file. It is bound into `textStore` while loaded. */
export function NotebookDocument({ editor, tabId, textStore }: { editor: EditorPath; tabId: string; textStore: NotebookTextStore }) {
  if (!platform.hasFeature("jupyter")) return <p className="p-4 text-sm text-ink-subtle">Notebooks are not available in this app.</p>
  return <NotebookEditor key={`${tabId}:${editor.generation}`} path={editor.path} textStore={textStore} />
}
