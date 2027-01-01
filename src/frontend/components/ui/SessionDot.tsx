// The dot of a session's state, the same wherever a session or its work shows: a pulsing dot for what goes on, a still ring for what has not begun, a sign for what waits for a look.
import { Check, createLucideIcon } from "lucide-react"
import { StatusDot, type StatusTone } from "./StatusDot"
import { cn } from "@/lib/utils"

/** What a session asks of the user: `needsYou` to act, `done` to look, the others nothing. */
export type SessionState = "needsYou" | "done" | "merging" | "working" | "pending"

const Exclamation = createLucideIcon("exclamation", [["path", { d: "M12 3v11", key: "stroke" }], ["path", { d: "M12 20.5v.01", key: "point" }]])

/** The states that wait for the user to look are signs of equal weight, the others dots. "Needs you" takes the color of the text beside it, so it brightens with a selected row. */
const SIGNS = {
  needsYou: { icon: Exclamation, className: "text-current" },
  done: { icon: Check, className: "text-diff-added" },
}

const PULSING_TONES: Record<"working" | "merging", StatusTone> = { working: "active", merging: "landing" }

/** Every dot takes the same room, so that titles line up. `className` may give it another size. */
export function SessionDot({ state, label, share = 0, className }: {
  state: SessionState
  /** What exactly goes on, for a screen reader and the tooltip; absent where text beside the dot says it. */
  label?: string
  /** Progress of a merge from 0 to 1, drawn as an arc around the dot. */
  share?: number
  className?: string
}) {
  const spoken = label ? { role: "img", "aria-label": label, title: label } : { "aria-hidden": true }
  return <span {...spoken} data-state={state} data-needs-user={state === "needsYou" || undefined} className={cn("inline-flex h-3 w-3 shrink-0 items-center justify-center", className)}>
    {(state === "needsYou" || state === "done") && <StateSign state={state} />}
    {(state === "working" || state === "merging") && <StatusDot tone={PULSING_TONES[state]} share={share} className="h-1/2 w-1/2" />}
    {state === "pending" && <PendingRing />}
  </span>
}

function StateSign({ state }: { state: keyof typeof SIGNS }) {
  const { icon: Icon, className } = SIGNS[state]
  return <Icon aria-hidden strokeWidth={3} className={cn("h-full w-full", className)} />
}

/** Its stroke follows the zoom of a diagram, where it would be too thin to see. */
function PendingRing() {
  return <span className="h-2/3 w-2/3 rounded-full ring-[length:calc(1px*var(--diagram-stroke-scale,1))] ring-inset ring-ink-faint" />
}
