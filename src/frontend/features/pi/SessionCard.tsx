// A session as the Alt+A panel (`PiSessionPicker`) and the sidebar's inbox (`SessionInbox`) show it.
import { useLayoutEffect, useRef, useState } from "react"
import type { PiRepository, SessionRow, SessionStatus } from "@/lib/client"
import { abbreviatePath, shortPath } from "@/lib/paths"
import { cn, compactElapsed } from "@/lib/utils"
import { PiStatusDot, piSessionFolder, piSessionRepository, piSessionWorktree } from "./usePiSidebar"

/** Widest a row's title and its details line get, one value so both edges line up. */
export const ROW_TEXT_WIDTH = "max-w-[16rem]"

/** `path` whole while it fits its box, else abbreviated to its first and last dir. */
function FittedPath({ path }: { path: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const [short, setShort] = useState(false)
  useLayoutEffect(() => {
    const element = ref.current
    if (!element) return
    const fit = () => {
      element.textContent = path
      const overflows = element.scrollWidth > element.clientWidth
      element.textContent = overflows ? abbreviatePath(path) : path
      setShort(overflows)
    }
    fit()
    if (typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(fit)
    observer.observe(element)
    return () => observer.disconnect()
  }, [path])
  return <span ref={ref} className="min-w-0 flex-1 truncate">{short ? abbreviatePath(path) : path}</span>
}

/** A session's state dot and title over its age, directory and worktree, or over `snippet`, the text a search found in it. */
export function SessionCard({ row, status, repositories, now, snippet }: { row: SessionRow; status: SessionStatus | undefined; repositories: readonly PiRepository[]; now: number; snippet?: string }) {
  const worktree = piSessionWorktree(row, piSessionRepository(row, repositories))
  return <span className="flex min-w-0 flex-1 flex-col py-0.5">
    <span className="flex min-w-0 items-center gap-2">
      <span className="flex w-1.5 shrink-0 justify-center">{status && <PiStatusDot status={status} />}</span>
      <span className={cn("truncate leading-5", ROW_TEXT_WIDTH)}>{row.title}</span>
    </span>
    {snippet !== undefined
      ? <span className={cn("ml-3.5 truncate text-[10px] text-ink-subtle", ROW_TEXT_WIDTH)}>{snippet}</span>
      : <span className={cn("ml-3.5 flex min-w-0 gap-2 text-[10px] tabular-nums text-ink-subtle", ROW_TEXT_WIDTH)}>
        <span className="w-6 shrink-0">{compactElapsed(Date.parse(row.updatedAt), now)}</span>
        <FittedPath path={shortPath(piSessionFolder(row, repositories))} />
        {worktree && <span className="max-w-[6rem] shrink-0 truncate">{worktree}</span>}
      </span>}
  </span>
}
