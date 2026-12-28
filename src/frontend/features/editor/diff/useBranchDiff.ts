// A branch's diff as a view works with it: `useBranchDiff` loads its files from the caller's read (parsed by ./branchPatch),
// `useBranchReview` runs the review comments on them (./useReviewSession). The caller owns where the diff comes from and who
// receives the review.
"use client"

import { useEffect, useMemo, useState } from "react"
import type { BranchChanges } from "@/lib/domain/files"
import { errorMessage } from "@/lib/utils"
import { parseBranchDiff, type BranchDiffFile } from "./branchPatch"
import type { StoredReviewNotes } from "./review"
import { useReviewSession, type ReviewTarget } from "./useReviewSession"
import type { FilePatch } from "./useRootDiff"

const NO_FILES: BranchDiffFile[] = []

/**
 * The files of the diff `read` answers, undefined until the first answer.
 *
 * - Read only while `isEnabled`: when first enabled and whenever `revision` differs from the one read last
 * - The files read last stay held while disabled and until the new ones arrive
 * - `read` has to keep its identity: a new one is another diff, read at once, and the files of the former one are dropped
 */
export function useBranchDiff(read: () => Promise<BranchChanges>, revision: string | number, isEnabled: boolean): { files: BranchDiffFile[] | undefined; error: string } {
  const [files, setFiles] = useState<BranchDiffFile[]>()
  const [error, setError] = useState("")
  const [currentRead, setCurrentRead] = useState(() => read)
  if (currentRead !== read) {
    setCurrentRead(() => read)
    setFiles(undefined)
    setError("")
  }
  // Stays while disabled, so that neither cancels a pending read nor repeats one once enabled again
  const [readRevision, setReadRevision] = useState<string | number>()
  if (isEnabled && readRevision !== revision) setReadRevision(revision)

  useEffect(() => {
    if (readRevision === undefined) return
    let cancelled = false
    read().then(
      (answer) => {
        if (cancelled) return
        setFiles((shown) => parseBranchDiff(answer, shown))
        setError("")
      },
      (cause: unknown) => {
        if (cancelled) return
        setFiles((shown) => shown ?? NO_FILES)
        setError(errorMessage(cause, "Could not load the changes"))
      },
    )
    return () => {
      cancelled = true
    }
  }, [read, readRevision])

  return { files, error }
}

/** The review of `files` as the diff views take it: the comments `storedNotes` holds, sent to `target`. */
export function useBranchReview(storedNotes: StoredReviewNotes, files: BranchDiffFile[] | undefined, target: ReviewTarget) {
  const shownFiles = files ?? NO_FILES
  const patches = useMemo<Record<string, FilePatch>>(() => Object.fromEntries(shownFiles.map((file) => [file.path, file.patch])), [shownFiles])
  const session = useReviewSession(storedNotes, target, shownFiles, patches)
  return { ...session, patches, canSend: target.canSend }
}
