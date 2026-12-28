// The state dot in the plan graph's tones: each has a shape or sign besides its colour.
import { Check, Minus, X } from "lucide-react"
import type { ComponentProps } from "react"
import { StatusDot } from "@/components/ui/StatusDot"
import { cn } from "@/lib/utils"
import type { StateTone } from "./planGraphModel"

const TONE_DOT: Record<Exclude<StateTone, "owner">, ComponentProps<typeof StatusDot>> = {
  done: { tone: "done", icon: Check },
  running: { tone: "active" },
  review: { tone: "landing", className: "scale-[0.8] rotate-45 rounded-none" },
  merging: { tone: "landing", className: "rounded-none [clip-path:polygon(0_0,100%_50%,0_100%)]" },
  // Its ring would be too thin to see in a diagram zoomed out
  waiting: { tone: "ready", hollow: true, className: "ring-[length:calc(1px*var(--diagram-stroke-scale,1))]" },
  blocked: { tone: "error", icon: Minus },
  quiet: { tone: "idle", icon: X },
}

export const AT_WORK_TONES: ReadonlySet<StateTone> = new Set<StateTone>(["running", "review", "merging"])

/** `share`: how much of the work is done, 0 to 1; shown only while it is on its way. */
export function StateDot({ tone, share, className }: { tone: StateTone; share?: number | null; className?: string }) {
  if (tone === "owner") {
    return (
      <svg aria-hidden viewBox="0 0 12 12" className={cn("inline-block h-3 w-3 shrink-0 fill-none stroke-warning", className)}>
        <path d="M6 2v4.5M6 9.75v0.01" strokeWidth={1.75} strokeLinecap="round" />
      </svg>
    )
  }
  if (share && AT_WORK_TONES.has(tone)) {
    // Smaller, so that the arc fits the room of a dot without one
    return <StatusDot tone={TONE_DOT[tone].tone} share={share} className={cn("h-3 w-3 scale-90 motion-reduce:animate-none", className)} />
  }
  const { className: toneClassName, ...dot } = TONE_DOT[tone]
  return <StatusDot {...dot} className={cn("h-3 w-3 motion-reduce:animate-none", toneClassName, className)} />
}
