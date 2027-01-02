// Tells whether an editor's new path is its file renamed or moved on this device, which keeps the editor, or another file, which needs a fresh one.
"use client"

import { useEffect, useState } from "react"
import { onFileMove } from "@/lib/client"

/** The file an editor shows: `generation` counts the other files opened there, a rename keeps it. Use it as the editor's key. */
export interface EditorPath {
  path: string
  generation: number
}

interface FollowedPath extends EditorPath {
  /** The paths the shown file went on to since `path`, in order. */
  movedTo: string[]
}

function withMove(shown: FollowedPath, from: string, to: string): FollowedPath {
  const isOfShownFile = from === (shown.movedTo.at(-1) ?? shown.path)
  if (!isOfShownFile) return shown
  return { ...shown, movedTo: to === shown.path ? [] : [...shown.movedTo, to] }
}

/** Follow `path` through renames. Each move counts once: another file that later takes one of its names is another file. */
export function useEditorPath(path: string): EditorPath {
  const [current, setCurrent] = useState<FollowedPath>({ path, generation: 0, movedTo: [] })
  useEffect(() => onFileMove(({ from, to }) => setCurrent((shown) => withMove(shown, from, to))), [])
  if (path !== current.path) {
    const step = current.movedTo.indexOf(path)
    const isRenamed = step !== -1
    setCurrent(isRenamed
      ? { ...current, path, movedTo: current.movedTo.slice(step + 1) }
      : { path, generation: current.generation + 1, movedTo: [] })
  }
  return current
}
