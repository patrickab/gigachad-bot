// The shared state dot in the plan graph's tones, for the card, the toolbar and the details, so that a state has one look.
// - Each tone has a sign or shape of its own besides its colour: a pulsing dot runs, a ring waits
import { Check, Minus, UserRound, X } from "lucide-react"
import type { ComponentProps } from "react"
import { StatusDot } from "@/components/ui/StatusDot"
import { cn } from "@/lib/utils"
import type { StateTone } from "./planGraphModel"

const TONE_DOT: Record<StateTone, ComponentProps<typeof StatusDot>> = {
  done: { tone: "done", icon: Check },
  running: { tone: "active" },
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
