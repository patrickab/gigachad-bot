// A task's diff and the pending review comments on it, sent to its coder as one message.
import { useCallback, useEffect, useRef, useState } from "react"
import type { BranchDiffFile } from "@/features/editor/diff/branchPatch"
import { useReviewNotes } from "@/features/editor/diff/review"
import { useBranchDiff, useBranchReview } from "@/features/editor/diff/useBranchDiff"
import { callFactory, getFactoryTaskDiff } from "@/lib/client"
import type { FactoryTask } from "@/lib/domain/factory"
import type { DiffStart } from "@/lib/domain/files"
import { FINISHED_STATES, shownState } from "./states"

const NO_FILES: BranchDiffFile[] = []

const reviewKey = (taskId: string) => `factory-task:${taskId}`

/**
 * The diff of task `taskId` and the pending review comments on it, which are kept across reloads.
 *
 * - The diff is read while `isDiffPaneShown` or comments are pending, again whenever `revision` changes
 * - A sent review clears its comments and calls `refresh`, a failed one keeps them
 * - A task that finishes while it is shown discards its comments
 */
export function useTaskReview(taskId: string, task: FactoryTask | undefined, revision: number, isDiffPaneShown: boolean, refresh: () => Promise<void>) {
  const storedNotes = useReviewNotes(reviewKey(taskId))
  const hasPendingComments = storedNotes.notes.length > 0
  const started = task && task.state !== null
  const [start, setStart] = useState<DiffStart>("target")
  // A merged task at rest shows its merge commit, which has one start
  const hasStartChoice = Boolean(started) && !(task?.merged && task.state === "done")
  const since = hasStartChoice ? start : "target"
  const readDiff = useCallback(() => getFactoryTaskDiff(taskId, since), [taskId, since])
  const { files: readFiles, error } = useBranchDiff(readDiff, revision, Boolean(started) && (isDiffPaneShown || hasPendingComments))
  // A task that has not started has nothing to compare with
  const files = readFiles ?? (started === false ? NO_FILES : undefined)
  const canMessage = task?.actions.includes("tasks.message") ?? false
  const review = useBranchReview(storedNotes, files, {
    canSend: canMessage && files !== undefined && !error,
    send: async (text) => {
      await callFactory("tasks.message", { id: taskId, text })
      void refresh()
    },
  })

  // A task first shown finished keeps the comments written on it
  const finished = task === undefined ? undefined : FINISHED_STATES.includes(shownState(task))
  const wasFinished = useRef(finished)
  const { notes, actions } = review
  useEffect(() => {
    if (finished && wasFinished.current === false) for (const note of notes) actions.removeNote(note.id)
    if (finished !== undefined) wasFinished.current = finished
  }, [finished, notes, actions])

  return { diff: { files, error, start: hasStartChoice ? { value: start, onChange: setStart } : undefined }, review }
}
