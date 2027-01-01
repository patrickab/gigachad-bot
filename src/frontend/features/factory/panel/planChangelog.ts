// What the repository's changelog says of one plan. Its entries name their plan, while their titles are free text.
import { shortTitle } from "./planGraph/planGraphModel"

/** `text` is Markdown, "" for an entry of a title only. */
export interface ChangelogEntry { title: string; text: string }

const ENTRY_START = /^## /m
/** The next day's heading ends a day's last entry. */
const NEXT_DAY = /^# .*$/m
const SOURCE_LINE = /^\*Brainstorm plan (.+) · `[^`]*`\*$/m

/** The entries of the plan named `planName`, in the changelog's order. */
export function changelogOfPlan(markdown: string, planName: string): ChangelogEntry[] {
  return markdown.split(ENTRY_START).slice(1).flatMap((section) => {
    const entry = section.split(NEXT_DAY)[0]
    if (entry.match(SOURCE_LINE)?.[1] !== planName) return []
    const [title, ...lines] = entry.split("\n")
    return [{ title: shortTitle({ kind: "wave", title }), text: lines.join("\n").replace(SOURCE_LINE, "").trim() }]
  })
}
