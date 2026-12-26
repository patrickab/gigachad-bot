// Git marks of changed files and their folders under the mounted roots, following every change of their git state.
"use client"

import { useEffect, useState } from "react"
import { usePageVisible } from "@/hooks/usePolling"
import { fetchRootDiffFiles, watchCheckouts } from "@/lib/client"
import type { DiffStatus } from "@/lib/domain/files"

export type GitMark = DiffStatus | "dirty"
type Marks = ReadonlyMap<string, GitMark>

const isSame = (a: Marks | undefined, b: Marks) => a?.size === b.size && [...a].every(([path, mark]) => b.get(path) === mark)

async function readMarks(root: string): Promise<Marks> {
  // An async wrapper turns a synchronous failure into the same "no marks" as a rejected read
  const result = await (async () => fetchRootDiffFiles(root, false))().catch(() => null)
  const marks = new Map<string, GitMark>()
  for (const file of result?.files ?? []) {
    const path = `${root.replace(/\/+$/, "")}/${file.path}`
    marks.set(path, file.status)
    for (let at = path.lastIndexOf("/"); at > root.length; at = path.lastIndexOf("/", at - 1)) marks.set(path.slice(0, at), "dirty")
  }
  return marks
}

/**
 * Git state of every changed file under the `roots` (absolute paths), and "dirty" for each folder above one.
 * - Reads when `active` turns true (the sidebar opens), a root again whenever its state changes on disk, all when the window regains focus; nothing while the page is hidden
 * - A root that is no git repository or cannot be read has no marks
 * Returns `markOf(path)`: the mark of a file or folder, undefined when clean.
 */
export function useGitStatus(roots: readonly string[], active: boolean): (path: string) => GitMark | undefined {
  const [marksByRoot, setMarksByRoot] = useState<ReadonlyMap<string, Marks>>(new Map())
  const rootsKey = roots.join("\n")
  const isPageVisible = usePageVisible()
  const isReading = active && isPageVisible && roots.length > 0

  useEffect(() => {
    if (!isReading) return
    const watchedRoots = rootsKey.split("\n")
    let isCurrent = true
    let started = 0
    const shown = new Map<string, number>()
    const read = async (root: string) => {
      const own = ++started
      const marks = await readMarks(root)
      // A slower earlier read must not bring back what a later one no longer found
      if (!isCurrent || own < (shown.get(root) ?? 0)) return
      shown.set(root, own)
      setMarksByRoot((previous) => isSame(previous.get(root), marks) ? previous : new Map(previous).set(root, marks))
    }
    const readAll = () => watchedRoots.forEach((root) => void read(root))
    readAll()
    window.addEventListener("focus", readAll)
    const stopWatching = watchCheckouts(watchedRoots, (root) => void read(root))
    return () => {
      isCurrent = false
      stopWatching()
      window.removeEventListener("focus", readAll)
    }
  }, [isReading, rootsKey])
  // Of the shown roots only: one that was removed keeps its marks unread
  return (path) => roots.map((root) => marksByRoot.get(root)?.get(path)).find((mark) => mark !== undefined)
}
