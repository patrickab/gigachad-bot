// A task's diff and the review comments on it. Consumes the backend's task diff and the core's `tasks.message`, and the
// editor diff's loading and review hooks (`useBranchDiff`, `useBranchReview`); provides `useTaskReview` (the diff, and the
// pending comments of one task, sent as one message that opens a round).
// - Comments are located on the diff, so pending ones keep it read whatever pane shows
import { useCallback, useEffect, useRef, useState } from "react"
import type { BranchDiffFile } from "@/features/editor/diff/branchPatch"
import { useBranchDiff, useBranchReview } from "@/features/editor/diff/useBranchDiff"
import { callFactory, getFactoryTaskDiff } from "@/lib/client"
import type { FactoryTask } from "@/lib/domain/factory"
import type { DiffStart } from "@/lib/domain/files"
import { FINISHED_STATES, shownState } from "./states"

const NO_FILES: BranchDiffFile[] = []

/** Storage key of a task's pending comments, they stay while the user moves between board and task. */
const reviewKey = (taskId: string) => `factory-task:${taskId}`

/**
 * The diff of task `taskId` and the pending review comments on it, `task` undefined until the list has it, `refresh` reading
 * the list again.
 *
 * - The diff is read at `revision` while `isDiffPaneShown` or comments are pending
 * - A task that has not started (no factory state yet) has no diff base: no files, no read, no error
 * - Sendable while the core accepts `tasks.message` for the task and the diff is read without error
 * - A sent review clears the comments it sent and reads the list again, a failed one keeps them and reports the error
 * - Comments are discarded when the task finishes while it is shown, as its diff then no longer moves
 */
export function useTaskReview(taskId: string, task: FactoryTask | undefined, revision: number, isDiffPaneShown: boolean, refresh: () => Promise<void>) {
  const [hasPendingComments, setHasPendingComments] = useState(false)
  const started = task && task.state !== null
  const [start, setStart] = useState<DiffStart>("target")
  // A merged task at rest shows its merge commit, which has one start
  const hasStartChoice = Boolean(started) && !(task?.merged && task.state === "done")
  const since = hasStartChoice ? start : "target"
  const readDiff = useCallback(() => getFactoryTaskDiff(taskId, since), [taskId, since])
  const { files: readFiles, error } = useBranchDiff(readDiff, revision, Boolean(started) && (isDiffPaneShown || hasPendingComments))
  const files = readFiles ?? (started === false ? NO_FILES : undefined)
  const canMessage = task?.actions.includes("tasks.message") ?? false
  const review = useBranchReview(reviewKey(taskId), files, {
    canSend: canMessage && files !== undefined && !error,
    send: async (text) => {
      await callFactory("tasks.message", { id: taskId, text })
      void refresh()
    },
  })
  // The notes come from the review, which needs the diff: they reach the diff read through state
  if (hasPendingComments !== review.notes.length > 0) setHasPendingComments(!hasPendingComments)

  // Known and unfinished before, finished now: a task first shown finished keeps the comments written on it
  const finished = task === undefined ? undefined : FINISHED_STATES.includes(shownState(task))
  const wasFinished = useRef(finished)
  const { notes, actions } = review
  useEffect(() => {
    if (finished && wasFinished.current === false) for (const note of notes) actions.removeNote(note.id)
    if (finished !== undefined) wasFinished.current = finished
  }, [finished, notes, actions])

  return { diff: { files, error, start: hasStartChoice ? { value: start, onChange: setStart } : undefined }, review }
}
