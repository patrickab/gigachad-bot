// The short texts of a workbench: a note in place of content, and what went wrong.
import type { ReactNode } from "react"
import { cn } from "@/lib/utils"

/** A quiet centered note filling a page or chat. A parent that is no flex column needs `h-full`. */
export function EditorNote({ children, className, role }: { children: ReactNode; className?: string; role?: "status" }) {
  return <div role={role} className={cn("flex min-h-0 flex-1 items-center justify-center text-xs text-ink-faint", className)}>{children}</div>
}

export function WorkbenchNotice({ children }: { children: ReactNode }) {
  return <span role="alert" className="truncate px-1 text-[11px] text-danger">{children}</span>
}
