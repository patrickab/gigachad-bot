// A task's changes. Consumes the backend's task diff, read from the task's branch (its changed files with line counts and one unified diff against
// its base), parsed by the editor's `parseBranchDiff`; provides `useTaskDiff` (the files, refetched on demand).
import { useEffect, useState } from "react"
import { getFactoryTaskDiff } from "@/lib/client"
import { parseBranchDiff, type BranchDiffFile } from "@/features/editor/diff/branchPatch"
import { errorMessage } from "@/lib/utils"

/**
 * The files of task `taskId`'s diff, undefined until the first answer.
 *
 * - Read on mount and again whenever `revision` changes, the shown files stay until the new ones arrive
 * - A task that has not `started` (no factory state yet) has no diff base: no files, no read, no error
 */
export function useTaskDiff(taskId: string, revision: number, started: boolean): { files: BranchDiffFile[] | undefined; error: string } {
  const [files, setFiles] = useState<BranchDiffFile[]>()
  const [error, setError] = useState("")
  if (!started && files === undefined) setFiles([])

  useEffect(() => {
    if (!started) return
    let cancelled = false
    getFactoryTaskDiff(taskId).then(
      (answer) => {
        if (cancelled) return
        setFiles((shown) => parseBranchDiff(answer, shown))
        setError("")
      },
      (cause: unknown) => {
        if (cancelled) return
        setFiles((shown) => shown ?? [])
        setError(errorMessage(cause, "Could not load the changes"))
      },
    )
    return () => {
      cancelled = true
    }
  }, [taskId, revision, started])

  return { files, error }
}
