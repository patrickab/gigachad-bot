// A branch's diff (a factory task's, a thread workspace's): ./DiffSurface over files parsed by ./branchPatch and a review session.
// - A branch's files are not edited from its diff
"use client"

import type { BranchDiffFile } from "./branchPatch"
import { DiffSurface, type DiffReview } from "./DiffSurface"

/** The pending review comments, the open draft and what edits them, from a review session (e.g. `useTaskReview`). */
export type BranchDiffReview = DiffReview

/** A branch's changes. `files` come parsed by `parseBranchDiff` (undefined while the first read runs), `root` names the branch. */
export function BranchDiff({ files, root, review }: { files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview }) {
  return <DiffSurface files={files} root={root} review={review} />
}
