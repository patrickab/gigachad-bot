// The app's dot for a state, everywhere a list, bar or card tells one at a glance.
// - Colour alone tells the tones apart; where it must not, `icon` puts a sign into a dot that `className` makes larger
import type { LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

export type StatusTone = "idle" | "active" | "attention" | "decision" | "error" | "done" | "ready" | "landing" | "active-landing"

const TONE_CLASS: Record<StatusTone, string> = {
  idle: "bg-ink-faint",
  active: "bg-working animate-pulse",
  attention: "bg-ink",
  decision: "bg-warning",
  error: "bg-danger",
  done: "bg-diff-added",
  ready: "bg-ink-subtle",
  landing: "bg-warning animate-pulse",
  "active-landing": "active-landing-dot",
}

const TONE_RING: Record<StatusTone, string> = {
  idle: "ring-ink-faint",
  active: "ring-working animate-pulse",
  attention: "ring-ink",
  decision: "ring-warning",
  error: "ring-danger",
  done: "ring-diff-added",
  ready: "ring-ink-subtle",
  landing: "ring-warning animate-pulse",
  "active-landing": "ring-working animate-pulse",
}

/** Small state dot: faint when nothing runs, pulsing blue while something works, solid ink when it waits on the user, yellow when the user has to decide, green when done, danger on failure, pulsing yellow while finished work is reviewed or merged, two pulses of blue and two of yellow in turns while both go on. `hollow` draws only its ring, `large` marks a supervisor. A size in `className` wins over both sizes. */
export function StatusDot({ tone, hollow = false, large = false, icon: Icon, className }: {
  tone: StatusTone; hollow?: boolean; large?: boolean; icon?: LucideIcon; className?: string
}) {
  return (
    <span aria-hidden className={cn(
      "inline-flex shrink-0 items-center justify-center rounded-full", large ? "h-2 w-2" : "h-1.5 w-1.5",
      hollow ? cn("ring-1 ring-inset", TONE_RING[tone]) : TONE_CLASS[tone], className,
    )}>
      {Icon && <Icon strokeWidth={4} className="h-3/4 w-3/4 text-paper" />}
    </span>
  )
}
