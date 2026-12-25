// A task for its reader, as markdown (the task view's Brief pane). Consumes the core's task, its
// last message (`tasks.get`) and its timeline (`tasks.timeline`), provides `taskBrief`: the brief, the final message once the task is finished, then what was said
// to and by its coder in order.
//
// - Brief: the request of the timeline's `task` entry
// - Messages, oldest first: every message sent to the coder but the request (`→`), its questions and the message that
//   ended each of its turns (`←`), each failed gate and each rejecting review (`→`)
import type { FactoryTask, FactoryTimelineEntry } from "@/lib/domain/factory"
import { FINISHED_STATES, shownState } from "./states"

/** Lines of a failed gate's output shown. */
const GATE_TAIL_LINES = 15

function clock(at: string): string {
  const time = new Date(at)
  return Number.isNaN(time.getTime()) ? "" : ` · ${String(time.getHours()).padStart(2, "0")}:${String(time.getMinutes()).padStart(2, "0")}`
}

function messages(entries: readonly FactoryTimelineEntry[]): string[] {
  const blocks: string[] = []
  const block = (entry: FactoryTimelineEntry, who: string, text: string) => blocks.push(`**${who}**${clock(entry.at)}\n\n${text.trim()}`)
  let users = 0
  entries.forEach((entry, index) => {
    if (entry.kind === "user") {
      // the first one is the request: the brief
      if (users++ > 0) block(entry, "→ to the coder", entry.data.text)
    } else if (entry.kind === "question") {
      block(entry, "← the coder asks", entry.data.text)
    } else if (entry.kind === "coder") {
      // what ended a turn: the last of the coder's messages in a row
      if (entries[index + 1]?.kind !== "coder") block(entry, "← from the coder", entry.data.text)
    } else if (entry.kind === "gate" && entry.data.exitCode !== 0) {
      const tail = entry.data.outputTail.trimEnd().split("\n").slice(-GATE_TAIL_LINES).join("\n")
      block(entry, `→ gate failed: \`${entry.data.argv.join(" ")}\``, `\`\`\`\n${tail}\n\`\`\``)
    } else if (entry.kind === "review" && !entry.data.approved) {
      block(entry, "→ review rejected", entry.data.findings.map((finding) => `- ${finding.severity} \`${finding.file}${finding.line === null ? "" : `:${finding.line}`}\` ${finding.text}`).join("\n"))
    }
  })
  return blocks
}

/** `task` as markdown; `lastMessage` is the core's, shown as the final message once the task is finished. */
export function taskBrief(
  task: Pick<FactoryTask, "state" | "interrupted" | "question">,
  lastMessage: string | null,
  entries: readonly FactoryTimelineEntry[],
): string {
  const request = entries.find((entry) => entry.kind === "task")?.data.request
  const final = FINISHED_STATES.includes(shownState(task)) ? lastMessage : null
  const said = messages(entries)
  return [
    "## Brief",
    request || "_not recorded yet_",
    ...(final ? ["## Final message", final] : []),
    ...(task.question ? ["## Open question", task.question] : []),
    "## Messages",
    said.length > 0 ? said.join("\n\n---\n\n") : "_none_",
  ].join("\n\n")
}
