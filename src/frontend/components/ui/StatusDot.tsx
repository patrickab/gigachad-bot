import { cn } from "@/lib/utils"

export type StatusTone = "idle" | "active" | "attention" | "error" | "done" | "ready" | "landing"

const TONE_CLASS: Record<StatusTone, string> = {
  idle: "bg-ink-faint",
  active: "bg-ink-muted animate-pulse",
  attention: "bg-ink",
  error: "bg-danger",
  done: "bg-diff-added",
  ready: "bg-ink-subtle",
  landing: "bg-warning animate-pulse",
}

const TONE_RING: Record<StatusTone, string> = {
  idle: "ring-ink-faint",
  active: "ring-ink-muted animate-pulse",
  attention: "ring-ink",
  error: "ring-danger",
  done: "ring-diff-added",
  ready: "ring-ink-subtle",
  landing: "ring-warning animate-pulse",
}

/** Small state dot: faint when nothing runs, pulsing while something works, solid ink when it waits on the user, danger on failure, pulsing yellow while finished work is reviewed or merged. `hollow` draws only its ring, `large` marks a supervisor. */
export function StatusDot({ tone, hollow = false, large = false }: { tone: StatusTone; hollow?: boolean; large?: boolean }) {
  return <span aria-hidden className={cn("shrink-0 rounded-full", large ? "h-2 w-2" : "h-1.5 w-1.5", hollow ? cn("ring-1 ring-inset", TONE_RING[tone]) : TONE_CLASS[tone])} />
}
