// A task for its reader, as markdown (the task view's Brief pane). Consumes the core's task, its
// last message (`tasks.get`) and its timeline (`tasks.timeline`), provides `taskBrief`. The text is the factory's
// (`agent-factory/detail-text`), as Pi shows it.
import { taskText } from "agent-factory/detail-text"
import type { FactoryTask, FactoryTimelineEntry } from "@/lib/domain/factory"
import { FINISHED_STATES, shownState } from "./states"

/** `task` as markdown; `lastMessage` is the core's, shown as the final message once the task is finished. */
export function taskBrief(
  task: Pick<FactoryTask, "state" | "interrupted" | "question">,
  lastMessage: string | null,
  entries: readonly FactoryTimelineEntry[],
): string {
  const finalMessage = FINISHED_STATES.includes(shownState(task)) ? lastMessage : null
  return taskText({ entries, role: "coder", finalMessage, openQuestion: task.question })
}
