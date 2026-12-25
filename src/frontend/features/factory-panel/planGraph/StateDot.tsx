// The shared state dot in the plan graph's tones, for the card, the toolbar and the details, so that a state has one look.
// - Each tone has a sign or shape of its own besides its colour: a pulsing disc builds, diamond is in review, triangle merges, a ring waits
// - Colours are the shared dot's: blue works, yellow is reviewed, merged or waits on the owner, green is done. Shape and sign tell the yellow ones apart
import { Check, Minus, UserRound, X } from "lucide-react"
import type { ComponentProps } from "react"
import { StatusDot } from "@/components/ui/StatusDot"
import { cn } from "@/lib/utils"
import type { StateTone } from "./planGraphModel"

const TONE_DOT: Record<StateTone, ComponentProps<typeof StatusDot>> = {
  done: { tone: "done", icon: Check },
  running: { tone: "active" },
  review: { tone: "landing", className: "scale-[0.8] rotate-45 rounded-none" },
  merging: { tone: "landing", className: "rounded-none [clip-path:polygon(0_0,100%_50%,0_100%)]" },
  // Its ring would be too thin to see in a diagram zoomed out
  waiting: { tone: "ready", hollow: true, className: "ring-[length:calc(1px*var(--diagram-stroke-scale,1))]" },
  owner: { tone: "decision", icon: UserRound },
  blocked: { tone: "error", icon: Minus },
  quiet: { tone: "idle", icon: X },
}

export function StateDot({ tone, className }: { tone: StateTone; className?: string }) {
  const { className: toneClassName, ...dot } = TONE_DOT[tone]
  return <StatusDot {...dot} className={cn("h-3 w-3 motion-reduce:animate-none", toneClassName, className)} />
}
