// A branch's diff (a factory task's, a thread workspace's): ./DiffSurface over files parsed by ./branchPatch and a review session.
// - A branch's files are not edited from its diff
"use client"

import type { BranchDiffFile } from "./branchPatch"
import type { AskProps } from "@/components/content/passages/Passages"
import type { ReactNode } from "react"
import { DiffSurface, type DiffReview, type DiffStartChoice } from "./DiffSurface"

/** The pending review comments, the open draft and what edits them, as `useBranchReview` answers them. */
export type BranchDiffReview = DiffReview

/** A branch's changes. `files` come parsed by `parseBranchDiff` (undefined while the first read runs), `root` names the branch. */
export function BranchDiff({ files, root, review, renderAsk, onClose, isShown, start }: {
  files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview; renderAsk?: (props: AskProps) => ReactNode; onClose?: () => void
  /** As in `DiffSurface`. */
  isShown?: boolean
  start?: DiffStartChoice
}) {
  return <DiffSurface files={files} root={root} review={review} renderAsk={renderAsk} onClose={onClose} isShown={isShown} start={start} />
}
