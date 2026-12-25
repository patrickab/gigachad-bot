// A task's diff and the review comments on it. Consumes the task's diff (`useTaskDiff`), the editor diff's review session
// (notes, drafts, delivery) and the core's `tasks.message`, provides `useTaskReview` (the diff, and the pending comments of
// one task, sent as one message that opens a round).
// - Comments are located on the diff, so pending ones keep it read whatever pane shows
import { useEffect, useMemo, useRef, useState } from "react"
import type { BranchDiffFile } from "@/features/editor/diff/branchPatch"
import { useReviewSession, type ReviewTarget } from "@/features/editor/diff/useReviewSession"
import type { FilePatch } from "@/features/editor/diff/useRootDiff"
import { callFactory } from "@/lib/client"
import type { FactoryTask } from "@/lib/domain/factory"
import { FINISHED_STATES, shownState } from "./states"
import { useTaskDiff } from "./useTaskDiff"

const NO_FILES: BranchDiffFile[] = []

/** Storage key of a task's pending comments, they stay while the user moves between board and task. */
const reviewKey = (taskId: string) => `factory-task:${taskId}`

/**
 * The diff of task `taskId` and the pending review comments on it, `task` undefined until the list has it, `refresh` reading
 * the list again.
 *
 * - The diff is read (`useTaskDiff` at `revision`) while `isDiffPaneShown` or comments are pending
 * - Sendable while the core accepts `tasks.message` for the task and the diff is read without error
 * - A sent review clears the comments it sent and reads the list again, a failed one keeps them and reports the error
 * - Comments are discarded when the task finishes while it is shown, as its diff then no longer moves
 */
export function useTaskReview(taskId: string, task: FactoryTask | undefined, revision: number, isDiffPaneShown: boolean, refresh: () => Promise<void>) {
  const [hasPendingComments, setHasPendingComments] = useState(false)
  const started = task && task.state !== null
  const diff = useTaskDiff(taskId, revision, started, isDiffPaneShown || hasPendingComments)
  const shownFiles = diff.files ?? NO_FILES
  const patches = useMemo<Record<string, FilePatch>>(() => Object.fromEntries(shownFiles.map((file) => [file.path, file.patch])), [shownFiles])
  const canMessage = task?.actions.includes("tasks.message") ?? false
  const target: ReviewTarget = {
    canSend: canMessage && diff.files !== undefined && !diff.error,
    send: async (text) => {
      await callFactory("tasks.message", { id: taskId, text })
      void refresh()
    },
  }
  const session = useReviewSession(reviewKey(taskId), target, shownFiles, patches)
  // The notes come from the session, which needs the diff: they reach the diff read through state
  if (hasPendingComments !== session.notes.length > 0) setHasPendingComments(!hasPendingComments)

  // Known and unfinished before, finished now: a task first shown finished keeps the comments written on it
  const finished = task === undefined ? undefined : FINISHED_STATES.includes(shownState(task))
  const wasFinished = useRef(finished)
  const { notes, actions } = session
  useEffect(() => {
    if (finished && wasFinished.current === false) for (const note of notes) actions.removeNote(note.id)
    if (finished !== undefined) wasFinished.current = finished
  }, [finished, notes, actions])

  return { diff, review: { ...session, patches, canSend: target.canSend } }
}
