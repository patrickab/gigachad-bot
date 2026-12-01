"use client"

import { useState } from "react"
import { usePolling } from "@/hooks/usePolling"
import { fetchRootDiffFiles } from "@/lib/backend/api"
import type { DiffStatus } from "@/lib/domain/files"

const POLL_INTERVAL_MS = 5000

export type GitMark = DiffStatus | "dirty"
type Marks = Map<string, GitMark>

const SAME: (a: Marks, b: Marks) => boolean = (a, b) => a.size === b.size && [...a].every(([path, mark]) => b.get(path) === mark)

/**
 * Git state of every changed file under the `roots` (absolute paths), and "dirty" for each folder above one.
 * Polls while `active`; a root that is no git repository or cannot be read has no marks.
 * Returns `markOf(path)`: the mark of a file or folder, undefined when clean.
 */
export function useGitStatus(roots: readonly string[], active: boolean): (path: string) => GitMark | undefined {
  const [marks, setMarks] = useState<Marks>(new Map())
  usePolling(async () => {
    const next: Marks = new Map()
    await Promise.all(roots.map(async (root) => {
      const result = await (async () => fetchRootDiffFiles(root, false))().catch(() => null)
      for (const file of result?.files ?? []) {
        const path = `${root.replace(/\/+$/, "")}/${file.path}`
        next.set(path, file.status)
        for (let at = path.lastIndexOf("/"); at > root.length; at = path.lastIndexOf("/", at - 1)) next.set(path.slice(0, at), "dirty")
      }
    }))
    setMarks((previous) => SAME(previous, next) ? previous : next)
  }, { intervalMs: POLL_INTERVAL_MS, active: active && roots.length > 0, refreshOnFocus: true, restartKey: roots.join("\n") })
  return (path) => marks.get(path)
}
