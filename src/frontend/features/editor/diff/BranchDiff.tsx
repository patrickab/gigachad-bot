// The diff of a branch with review comments; its files are not edited here.
"use client"

import type { BranchDiffFile } from "./branchPatch"
import type { AskProps } from "@/components/content/passages/Passages"
import type { ReactNode } from "react"
import { DiffSurface, type DiffReview, type DiffStartChoice } from "./DiffSurface"

export type BranchDiffReview = DiffReview

/** `files` is undefined while the first read runs, `root` names the branch. */
export function BranchDiff({ files, root, review, renderAsk, onClose, isShown, start }: {
  files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview; renderAsk?: (props: AskProps) => ReactNode; onClose?: () => void
  isShown?: boolean
  start?: DiffStartChoice
}) {
  return <DiffSurface files={files} root={root} review={review} renderAsk={renderAsk} onClose={onClose} isShown={isShown} start={start} />
}
