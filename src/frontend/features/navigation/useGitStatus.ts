// Git marks of changed files and their folders under the mounted roots, read when the sidebar opens and on focus.
"use client"

import { useEffect, useState } from "react"
import { fetchRootDiffFiles } from "@/lib/client"
import type { DiffStatus } from "@/lib/domain/files"

export type GitMark = DiffStatus | "dirty"
type Marks = Map<string, GitMark>

const SAME: (a: Marks, b: Marks) => boolean = (a, b) => a.size === b.size && [...a].every(([path, mark]) => b.get(path) === mark)

/**
 * Git state of every changed file under the `roots` (absolute paths), and "dirty" for each folder above one.
 * Reads when `active` turns true (the sidebar opens) and when the window regains focus, not on a timer; a root that is no git repository or cannot be read has no marks.
 * Returns `markOf(path)`: the mark of a file or folder, undefined when clean.
 */
export function useGitStatus(roots: readonly string[], active: boolean): (path: string) => GitMark | undefined {
  const [marks, setMarks] = useState<Marks>(new Map())
  const rootsKey = roots.join("\n")
  const isReading = active && roots.length > 0

  useEffect(() => {
    if (!isReading) return
    let isCurrent = true
    const read = async () => {
      const next: Marks = new Map()
      await Promise.all(rootsKey.split("\n").map(async (root) => {
        // An async wrapper turns a synchronous failure into the same "no marks" as a rejected read
        const result = await (async () => fetchRootDiffFiles(root, false))().catch(() => null)
        for (const file of result?.files ?? []) {
          const path = `${root.replace(/\/+$/, "")}/${file.path}`
          next.set(path, file.status)
          for (let at = path.lastIndexOf("/"); at > root.length; at = path.lastIndexOf("/", at - 1)) next.set(path.slice(0, at), "dirty")
        }
      }))
      if (isCurrent) setMarks((previous) => SAME(previous, next) ? previous : next)
    }
    void read()
    const onFocus = () => void read()
    window.addEventListener("focus", onFocus)
    return () => {
      isCurrent = false
      window.removeEventListener("focus", onFocus)
    }
  }, [isReading, rootsKey])
  return (path) => marks.get(path)
}
