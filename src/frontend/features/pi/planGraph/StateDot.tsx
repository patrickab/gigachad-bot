// The dot of a node's state in the plan graph, shared by the card and the details strip so that a state has one colour.
import { cn } from "@/lib/utils"
import type { StateTone } from "./planGraphModel"

const TONE_CLASS: Record<StateTone, string> = {
  done: "bg-diff-added",
  running: "bg-ink animate-pulse motion-reduce:animate-none",
  waiting: "ring-1 ring-inset ring-ink-muted",
  owner: "bg-warning",
  quiet: "bg-ink-faint",
}

export function StateDot({ tone }: { tone: StateTone }) {
  return <span aria-hidden className={cn("h-2 w-2 shrink-0 rounded-full", TONE_CLASS[tone])} />
}
