// One line of what waits for the user: its bullet unfolds the details where it has any.
"use client"

import { useId, useState, type ReactNode } from "react"
import { ChevronRight } from "lucide-react"
import { cn } from "@/lib/utils"

interface BulletLineProps {
  /** What the details belong to, for a screen reader. */
  name: string
  /** Nothing when the line says all. */
  details?: ReactNode
  /** What stands between the line and its details. */
  below?: ReactNode
  /** Rows tall enough for a finger. */
  touch?: boolean
  children: ReactNode
}

export function BulletLine({ name, details, below, touch = false, children }: BulletLineProps) {
  const [isUnfolded, setUnfolded] = useState(false)
  const detailsId = useId()
  return (
    <>
      <div className={cn("flex items-start gap-1", touch && "items-center")}>
        {details
          ? <button type="button" aria-label={`Details of ${name}`} aria-expanded={isUnfolded} aria-controls={isUnfolded ? detailsId : undefined} onClick={() => setUnfolded(!isUnfolded)}
              className={cn("flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-ink-subtle transition-colors hover:bg-hover hover:text-ink", touch && "size-11")}>
              <ChevronRight aria-hidden className={cn("h-3.5 w-3.5 transition-transform", isUnfolded && "rotate-90")} />
            </button>
          : <span aria-hidden className={cn("flex h-6 w-6 shrink-0 items-center justify-center", touch && "size-11")}><span className="size-1 rounded-full bg-ink-faint" /></span>}
        {children}
      </div>
      {below}
      {details && isUnfolded && <div id={detailsId} className={cn("py-1 pl-8", touch && "pl-14")}>{details}</div>}
    </>
  )
}
