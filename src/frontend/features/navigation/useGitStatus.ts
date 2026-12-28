// Tells the sidebar which files and folders of the mounted roots git sees as changed.
"use client"

import { useEffect, useState } from "react"
import { usePageVisible } from "@/hooks/usePolling"
import { fetchRootDiffFiles, watchCheckouts } from "@/lib/client"
import type { DiffStatus } from "@/lib/domain/files"

export type GitMark = DiffStatus | "dirty"
type Marks = ReadonlyMap<string, GitMark>

const isSame = (a: Marks | undefined, b: Marks) => a?.size === b.size && [...a].every(([path, mark]) => b.get(path) === mark)

async function readMarks(root: string): Promise<Marks> {
  // Also refused for a root that is no git repository
  const result = await fetchRootDiffFiles(root, false).catch(() => null)
  const marks = new Map<string, GitMark>()
  for (const file of result?.files ?? []) {
    const path = `${root.replace(/\/+$/, "")}/${file.path}`
    marks.set(path, file.status)
    for (let at = path.lastIndexOf("/"); at > root.length; at = path.lastIndexOf("/", at - 1)) marks.set(path.slice(0, at), "dirty")
  }
  return marks
}

/**
 * The mark of a file or folder under the `roots` (absolute paths), undefined when clean. A folder holding changes is "dirty".
 *
 * - Follows changes on disk while `active` and the page is visible
 * - A root that is no git repository or cannot be read has no marks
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
    let startedReads = 0
    const shownReadByRoot = new Map<string, number>()
    const read = async (root: string) => {
      const ownRead = ++startedReads
      const marks = await readMarks(root)
      const isOvertaken = ownRead < (shownReadByRoot.get(root) ?? 0)
      if (!isCurrent || isOvertaken) return
      shownReadByRoot.set(root, ownRead)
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
  // Marks of a root that was removed stay in the state
  return (path) => roots.map((root) => marksByRoot.get(root)?.get(path)).find((mark) => mark !== undefined)
}
