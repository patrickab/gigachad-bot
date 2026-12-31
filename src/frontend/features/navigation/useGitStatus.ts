// Tells the sidebar which files and folders of the mounted roots git sees as changed.
"use client"

import { useEffect, useState } from "react"
import { usePageVisible } from "@/hooks/usePolling"
import { fetchRootDiffFiles, watchCheckouts } from "@/lib/client"
import type { DiffStatus, RootDiffFiles } from "@/lib/domain/files"

export type GitMark = DiffStatus | "dirty"
type Marks = ReadonlyMap<string, GitMark>

const isSame = (a: Marks | undefined, b: Marks) => a?.size === b.size && [...a].every(([path, mark]) => b.get(path) === mark)

function marksOf(root: string, files: RootDiffFiles["files"]): Marks {
  const marks = new Map<string, GitMark>()
  for (const file of files) {
    const path = `${root.replace(/\/+$/, "")}/${file.path}`
    marks.set(path, file.status)
    for (let at = path.lastIndexOf("/"); at > root.length; at = path.lastIndexOf("/", at - 1)) marks.set(path.slice(0, at), "dirty")
  }
  return marks
}

/**
 * The mark of a file or folder under the `roots` (absolute paths), undefined when clean. A folder holding changes is "dirty".
 *
 * - Follows changes on disk while the page is visible
 * - The window's focus reads only the roots that the server does not watch or whose last read failed
 * - A root that is no git repository or cannot be read has no marks
 */
export function useGitStatus(roots: readonly string[]): (path: string) => GitMark | undefined {
  const [marksByRoot, setMarksByRoot] = useState<ReadonlyMap<string, Marks>>(new Map())
  const rootsKey = roots.join("\n")
  const isPageVisible = usePageVisible()
  const isReading = isPageVisible && roots.length > 0

  useEffect(() => {
    if (!isReading) return
    const shownRoots = rootsKey.split("\n")
    let isCurrent = true
    let startedReads = 0
    const shownReadByRoot = new Map<string, number>()
    const unwatchedRoots = new Set<string>()
    const failedRoots = new Set<string>()
    const read = async (root: string) => {
      const ownRead = ++startedReads
      const result = await fetchRootDiffFiles(root, false).catch(() => null)
      const isOvertaken = ownRead < (shownReadByRoot.get(root) ?? 0)
      if (!isCurrent || isOvertaken) return
      shownReadByRoot.set(root, ownRead)
      if (result) failedRoots.delete(root)
      else failedRoots.add(root)
      const marks = marksOf(root, result?.files ?? [])
      setMarksByRoot((previous) => isSame(previous.get(root), marks) ? previous : new Map(previous).set(root, marks))
    }
    const readUnreported = () => new Set([...unwatchedRoots, ...failedRoots]).forEach((root) => void read(root))
    shownRoots.forEach((root) => void read(root))
    window.addEventListener("focus", readUnreported)
    const stopWatching = watchCheckouts(shownRoots, (root) => void read(root), { onUnwatched: (root) => unwatchedRoots.add(root) })
    return () => {
      isCurrent = false
      stopWatching()
      window.removeEventListener("focus", readUnreported)
    }
  }, [isReading, rootsKey])
  // Marks of a root that was removed stay in the state
  return (path) => roots.map((root) => marksByRoot.get(root)?.get(path)).find((mark) => mark !== undefined)
}
