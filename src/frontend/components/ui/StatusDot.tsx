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
  "active-landing": "active-landing active-landing-dot",
}

/** Colour and pulse of a dot with an arc, on the element around both so they never drift apart. */
const TONE_INK: Record<StatusTone, string> = {
  idle: "text-ink-faint",
  active: "text-working animate-pulse",
  attention: "text-ink",
  decision: "text-warning",
  error: "text-danger",
  done: "text-diff-added",
  ready: "text-ink-subtle",
  landing: "text-warning animate-pulse",
  "active-landing": "active-landing",
}

const ARC_SIZE = 14
const ARC_RADIUS = 6.25
const ARC_LENGTH = 2 * Math.PI * ARC_RADIUS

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

/** Small state dot: faint when nothing runs, pulsing blue while something works, solid ink when it waits on the user, yellow when the user has to decide, green when done, danger on failure, pulsing yellow while finished work is reviewed or merged, a blue and a yellow pulse in turns while both go on. `hollow` draws only its ring, `large` marks a supervisor. A size in `className` wins over both sizes. `share` (0 to 1) puts a slowly turning arc of that length around the dot, in its colour. */
export function StatusDot({ tone, hollow = false, large = false, share = 0, label, icon: Icon, className }: {
  tone: StatusTone; hollow?: boolean; large?: boolean; share?: number; icon?: LucideIcon; className?: string
  /** Says the state to a screen reader, where no text beside the dot does. */
  label?: string
}) {
  const spoken = label ? { role: "img", "aria-label": label } : { "aria-hidden": true }
  const size = large ? "h-2 w-2" : "h-1.5 w-1.5"
  if (share > 0) {
    return (
      <span {...spoken} data-share={Math.round(share * 100)} className={cn("relative inline-flex shrink-0 items-center justify-center", size, TONE_INK[tone])}>
        <span className={cn("h-full w-full rounded-full bg-current", tone === "active-landing" && "active-landing-dot")} />
        <svg viewBox={`0 0 ${ARC_SIZE} ${ARC_SIZE}`} className="absolute left-1/2 top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 fill-none stroke-current">
          <circle
            cx={ARC_SIZE / 2} cy={ARC_SIZE / 2} r={ARC_RADIUS} strokeWidth={1.25} strokeLinecap="round"
            strokeDasharray={`${ARC_LENGTH * Math.min(1, share)} ${ARC_LENGTH}`}
            className="origin-center animate-[spin_6s_linear_infinite] transition-[stroke-dasharray] duration-500 motion-reduce:animate-none motion-reduce:transition-none"
          />
        </svg>
      </span>
    )
  }
  return (
    <span {...spoken} className={cn(
      "inline-flex shrink-0 items-center justify-center rounded-full", size,
      hollow ? cn("ring-1 ring-inset", TONE_RING[tone]) : TONE_CLASS[tone], className,
    )}>
      {Icon && <Icon strokeWidth={4} className="h-3/4 w-3/4 text-paper" />}
    </span>
  )
}
