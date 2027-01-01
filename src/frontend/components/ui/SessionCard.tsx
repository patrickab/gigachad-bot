// One agent session or chat in a picker: its state and title, with age and place on a second line.
import type { ReactNode } from "react"
import { cn, compactElapsed } from "@/lib/utils"

export const SESSION_TEXT_WIDTH = "max-w-[16rem]"

export interface SessionCardProps {
  title: string
  /** The state dot. null keeps its column free, so titles line up; left out, there is no column. */
  mark?: ReactNode
  /** Holds something the user has not seen yet. */
  isUnread?: boolean
  /** Where the session belongs, e.g. its project. */
  place?: ReactNode
  /** When it was last used (ms), null when unknown. */
  at: number | null
  now: number
  /** The text a search found in it, shown in place of the details. */
  snippet?: ReactNode
}

export function SessionCard({ title, mark, isUnread = false, place, at, now, snippet }: SessionCardProps) {
  const age = at === null ? "" : compactElapsed(at, now)
  const hasMark = mark !== undefined
  const detailClass = cn("text-[10px] text-ink-subtle", hasMark && "ml-5", SESSION_TEXT_WIDTH)
  return <span className="flex min-w-0 flex-1 flex-col py-0.5">
    <span className="flex min-w-0 items-center gap-2">
      {hasMark && <span className="flex w-3 shrink-0 justify-center">{mark}</span>}
      <span className={cn("truncate leading-5", SESSION_TEXT_WIDTH, isUnread && "font-semibold")}>{title}</span>
    </span>
    {snippet !== undefined
      ? <span className={cn("truncate", detailClass)}>{snippet}</span>
      : <span className={cn("flex min-w-0 gap-2 tabular-nums", detailClass)}>
        <span className="w-6 shrink-0">{age}</span>
        {place}
      </span>}
  </span>
}
