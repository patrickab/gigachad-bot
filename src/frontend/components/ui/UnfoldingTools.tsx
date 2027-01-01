// A toolbar button that unfolds further tools sideways, for those rarely needed.
"use client"

import type { ReactNode } from "react"
import { ChevronRight, type LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"
import { toolButton } from "./ToolbarButtons"

/** `opensTo` is the side the tools unfold to: left for a button at the right end of its bar. */
export function UnfoldingTools({ icon: Icon, label, isOpen, onToggle, opensTo = "right", children }: {
  icon: LucideIcon
  label: string
  isOpen: boolean
  onToggle: () => void
  opensTo?: "left" | "right"
  children: ReactNode
}) {
  const isChevronTurned = isOpen === (opensTo === "right")
  // Folded they stay mounted: what one of them is doing goes on
  const tools = <div hidden={!isOpen} className={cn("motion-expand-in items-center gap-1", isOpen && "flex")}>{children}</div>
  return <>
    {opensTo === "left" && tools}
    <button type="button" aria-label={label} aria-expanded={isOpen} onClick={onToggle} className={cn(toolButton(isOpen), "flex items-center")}>
      <Icon className="h-4 w-4" />
      <ChevronRight className={cn("-mr-0.5 h-2.5 w-2.5 transition-transform", isChevronTurned && "rotate-180")} />
    </button>
    {opensTo === "right" && tools}
  </>
}
