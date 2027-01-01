// The app's small dot for a state, by colour. It pulses while something goes on.
import type { LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"

/** `attention` waits on the user, `decision` on a choice of theirs, `landing` is finished work under review or merge. */
export type StatusTone = "idle" | "active" | "attention" | "decision" | "error" | "done" | "ready" | "landing"

/** Marked with `data-needs-user`, which the fade while typing spares (app/globals.css). */
const USER_TONES: ReadonlySet<StatusTone> = new Set<StatusTone>(["attention", "decision", "error"])

const TONE_CLASS: Record<StatusTone, string> = {
  idle: "bg-ink-faint",
  active: "bg-working animate-pulse",
  attention: "bg-ink",
  decision: "bg-warning",
  error: "bg-danger",
  done: "bg-diff-added",
  ready: "bg-ink-subtle",
  landing: "bg-warning animate-pulse",
}

/** Colour and pulse of a dot with an arc, for the element around both, so that they pulse in step. */
const TONE_INK: Record<StatusTone, string> = {
  idle: "text-ink-faint",
  active: "text-working animate-pulse",
  attention: "text-ink",
  decision: "text-warning",
  error: "text-danger",
  done: "text-diff-added",
  ready: "text-ink-subtle",
  landing: "text-warning animate-pulse",
}

// In units where the dot is 6 wide: the arc starts just inside the dot's edge, so no gap shows at any size
const ARC_SIZE = 8.4
const ARC_WIDTH = 1.4
const ARC_RADIUS = (ARC_SIZE - ARC_WIDTH) / 2
const ARC_LENGTH = 2 * Math.PI * ARC_RADIUS

export function StatusDot({ tone, share = 0, label, icon: Icon, className }: {
  tone: StatusTone
  /** Progress from 0 to 1, drawn as an arc around the dot. With one, `icon` has no effect. */
  share?: number
  /** A sign inside the dot, where colour alone must not tell the state. It needs a larger size in `className`. */
  icon?: LucideIcon
  className?: string
  /** Says the state to a screen reader and as the dot's tooltip, where no text beside the dot does. */
  label?: string
}) {
  const spoken = { ...(label ? { role: "img", "aria-label": label, title: label } : { "aria-hidden": true }), "data-needs-user": USER_TONES.has(tone) || undefined }
  if (share > 0) {
    return (
      <span {...spoken} data-share={Math.round(share * 100)} className={cn("relative inline-flex h-1.5 w-1.5 shrink-0", TONE_INK[tone], className)}>
        <span className="relative h-full w-full blur-[0.4px] animate-[status-dot-breathe_2s_ease-in-out_infinite] motion-reduce:animate-none">
          <span className="absolute inset-0 rounded-full bg-current" />
          <svg viewBox={`0 0 ${ARC_SIZE} ${ARC_SIZE}`} className="absolute -left-[20%] -top-[20%] h-[140%] w-[140%] max-w-none fill-none stroke-current">
            <circle cx={ARC_SIZE / 2} cy={ARC_SIZE / 2} r={ARC_RADIUS} strokeWidth={ARC_WIDTH} className="opacity-25" />
            <circle
              cx={ARC_SIZE / 2} cy={ARC_SIZE / 2} r={ARC_RADIUS} strokeWidth={ARC_WIDTH}
              strokeDasharray={`${ARC_LENGTH * Math.min(1, share)} ${ARC_LENGTH}`}
              className="origin-center animate-[spin_6s_linear_infinite] transition-[stroke-dasharray] duration-500 motion-reduce:animate-none motion-reduce:transition-none"
            />
          </svg>
        </span>
      </span>
    )
  }
  return (
    <span {...spoken} className={cn(
      "inline-flex h-1.5 w-1.5 shrink-0 items-center justify-center rounded-full", TONE_CLASS[tone], className)}>
      {Icon && <Icon strokeWidth={4} className="h-3/4 w-3/4 text-paper" />}
    </span>
  )
}
