// Review comments on a task's diff. Consumes the editor diff's review session (notes, drafts, delivery) and the core's
// `tasks.message`, provides `useTaskReview` (the pending comments of one task, sent as one message, `formatBranchReview`,
// that opens a round).
import { useEffect, useMemo, useRef } from "react"
import { formatBranchReview, type BranchDiffFile } from "@/features/editor/diff/branchPatch"
import { useReviewSession, type ReviewTarget } from "@/features/editor/diff/useReviewSession"
import type { FilePatch } from "@/features/editor/diff/useRootDiff"
import { callFactory } from "@/lib/client"
import { FINISHED_STATES, type FactoryShownState } from "./states"

const NO_FILES: BranchDiffFile[] = []

/** Storage key of a task's pending comments, they stay while the user moves between board and task. */
const reviewKey = (taskId: string) => `factory-task:${taskId}`

/**
 * Pending review comments of task `taskId` on its diff `files`, shown as `state`.
 *
 * - Sendable while `canSend`: the core accepts `tasks.message` for the task
 * - A sent review clears the comments it sent, a failed one keeps them and reports the error
 * - Comments are discarded when the task finishes while it is shown, as its diff then no longer moves
 */
export function useTaskReview(taskId: string, state: FactoryShownState | undefined, canSend: boolean, files: BranchDiffFile[] | undefined) {
  const shownFiles = files ?? NO_FILES
  const patches = useMemo<Record<string, FilePatch>>(() => Object.fromEntries(shownFiles.map((file) => [file.path, file.patch])), [shownFiles])
  const target: ReviewTarget = {
    canSend,
    format: formatBranchReview,
    send: async (text) => {
      await callFactory("tasks.message", { id: taskId, text })
    },
  }
  const session = useReviewSession(reviewKey(taskId), target, shownFiles, patches)

  // Known and unfinished before, finished now: a task first shown finished keeps the comments written on it
  const finished = state === undefined ? undefined : FINISHED_STATES.includes(state)
  const wasFinished = useRef(finished)
  const { notes, actions } = session
  useEffect(() => {
    if (finished && wasFinished.current === false) for (const note of notes) actions.removeNote(note.id)
    if (finished !== undefined) wasFinished.current = finished
  }, [finished, notes, actions])

  return { ...session, patches, canSend: target.canSend }
}
