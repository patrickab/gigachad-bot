// A task for its reader, as markdown: its request, final message, open question and messages.
import { taskText } from "agent-factory/detail-text"
import type { FactoryTask, FactoryTimelineEntry } from "@/lib/domain/factory"
import { FINISHED_STATES, shownState } from "./states"

/** `lastMessage` shows as the final message once the task is finished. */
export function taskBrief(
  task: Pick<FactoryTask, "state" | "interrupted" | "question">,
  lastMessage: string | null,
  entries: readonly FactoryTimelineEntry[],
): string {
  const finalMessage = FINISHED_STATES.includes(shownState(task)) ? lastMessage : null
  return taskText({ entries, role: "coder", finalMessage, openQuestion: task.question })
}
