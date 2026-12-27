// What a picker shows of one session, an agent's or a chat's: its title, state, place and age, the details on a second line. A sidebar shows one as a `ListRow`.
// - Takes plain values, so any list can use it; opening, archiving and grouping stay with the list
import type { ReactNode } from "react"
import { cn, compactElapsed } from "@/lib/utils"

/** Widest its lines get, one value so their edges line up. */
export const SESSION_TEXT_WIDTH = "max-w-[16rem]"

export interface SessionCardProps {
  title: string
  /** The state dot. null keeps its column free, so titles line up; left out, there is no column. */
  mark?: ReactNode
  /** Where the session belongs: its project, or folder and worktree. */
  place?: ReactNode
  /** When it was last used (ms), null when unknown. */
  at: number | null
  now: number
  /** The text a search found in it, shown in place of the details. */
  snippet?: ReactNode
}

export function SessionCard({ title, mark, place, at, now, snippet }: SessionCardProps) {
  const age = at === null ? "" : compactElapsed(at, now)
  const hasMark = mark !== undefined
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
