// A task's changes. Consumes the backend's task diff, read from the task's branch (its changed files with line counts and one unified diff against
// its base), parsed by the editor's `parseBranchDiff`; provides `useTaskDiff` (the files, read only while needed: `taskReview` says when).
import { useEffect, useState } from "react"
import { getFactoryTaskDiff } from "@/lib/client"
import { parseBranchDiff, type BranchDiffFile } from "@/features/editor/diff/branchPatch"
import { errorMessage } from "@/lib/utils"

/**
 * The files of task `taskId`'s diff, undefined until the first answer.
 *
 * - Read only while `isNeeded`: when first needed and whenever `revision` differs from the one read last
 * - The files read last stay held while not needed and until the new ones arrive
 * - A task that has not `started` (no factory state yet) has no diff base: no files, no read, no error
 * - While `started` is undefined (the task is not known yet) nothing is read and the files stay undefined
 */
export function useTaskDiff(taskId: string, revision: number, started: boolean | undefined, isNeeded: boolean): { files: BranchDiffFile[] | undefined; error: string } {
  const [files, setFiles] = useState<BranchDiffFile[]>()
  const [error, setError] = useState("")
  if (started === false && files === undefined) setFiles([])
  // Stays while not needed, so that neither cancels a pending read nor repeats one once needed again
  const [readRevision, setReadRevision] = useState<number>()
  if (started && isNeeded && readRevision !== revision) setReadRevision(revision)

  useEffect(() => {
    if (readRevision === undefined) return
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
  }, [taskId, readRevision])

  return { files, error }
}
