// The state dot in the plan graph's tones: what a session can also be looks as it does for a session.
import { Minus, X } from "lucide-react"
import { SessionDot, type SessionState } from "@/components/ui/SessionDot"
import { cn } from "@/lib/utils"
import type { StateTone } from "./planGraphModel"

const SESSION_STATES = {
  owner: "needsYou", done: "done", running: "working", review: "merging", merging: "merging", waiting: "pending",
} satisfies Partial<Record<StateTone, SessionState>>

/** States no session has. A blocked one is its supervisor's to solve, so it stays quieter than what needs the user. */
const OWN_SIGNS = {
  blocked: { icon: Minus, className: "text-ink-muted" },
  quiet: { icon: X, className: "text-ink-faint" },
}

/** `label` says the state where no text beside the dot does. */
export function StateDot({ tone, label, className }: { tone: StateTone; label?: string; className?: string }) {
  if (tone !== "blocked" && tone !== "quiet") return <SessionDot state={SESSION_STATES[tone]} label={label} className={className} />
  const { icon: Icon, className: inkClass } = OWN_SIGNS[tone]
  const spoken = label ? { role: "img", "aria-label": label } : { "aria-hidden": true }
  return <Icon {...spoken} strokeWidth={3} className={cn("inline-block h-3 w-3 shrink-0", inkClass, className)} />
}
