// What a list shows of one session, an agent's or a chat's: its title, state, place and age.
// - Takes plain values, so any list can use it; opening, archiving and grouping stay with the list
import type { ReactNode } from "react"
import { cn, compactElapsed } from "@/lib/utils"

/** Widest a spacious card's lines get, one value so their edges line up. */
export const SESSION_TEXT_WIDTH = "max-w-[16rem]"

export interface SessionCardProps {
  /** `compact`: one line, for the sidebar. `spacious`: the details on a second line, for pickers. */
  density: "compact" | "spacious"
  title: string
  /** The state dot. null keeps its column free, so titles line up; left out, there is no column. */
  mark?: ReactNode
  /** Where the session belongs: its project, or folder and worktree. */
  place?: ReactNode
  /** When it was last used (ms), null when unknown. */
  at: number | null
  now: number
  /** The text a search found in it, shown in place of the details; spacious only. */
  snippet?: ReactNode
}

export function SessionCard({ density, title, mark, place, at, now, snippet }: SessionCardProps) {
  const age = at === null ? "" : compactElapsed(at, now)
  const hasMark = mark !== undefined
  if (density === "compact") {
    return <span className="flex min-w-0 flex-1 items-center gap-2">
      {hasMark && <span className="flex w-3 shrink-0 justify-center">{mark}</span>}
      <span className={cn("min-w-0 flex-1 truncate", hasMark && "pl-1")}>{title}</span>
      {place && <span className="max-w-24 shrink-0 truncate text-[10px] text-ink-subtle">{place}</span>}
      <span className="w-6 shrink-0 text-right text-[10px] tabular-nums text-ink-subtle">{age}</span>
    </span>
  }
  const detailClass = cn("text-[10px] text-ink-subtle", hasMark && "ml-3.5", SESSION_TEXT_WIDTH)
  return <span className="flex min-w-0 flex-1 flex-col py-0.5">
    <span className="flex min-w-0 items-center gap-2">
      {hasMark && <span className="flex w-1.5 shrink-0 justify-center">{mark}</span>}
      <span className={cn("truncate leading-5", SESSION_TEXT_WIDTH)}>{title}</span>
    </span>
    {snippet !== undefined
      ? <span className={cn("truncate", detailClass)}>{snippet}</span>
      : <span className={cn("flex min-w-0 gap-2 tabular-nums", detailClass)}>
        <span className="w-6 shrink-0">{age}</span>
        {place}
      </span>}
  </span>
}
