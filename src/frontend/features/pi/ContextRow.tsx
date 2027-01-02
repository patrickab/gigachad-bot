// The dashed row that folds out context the harness changed or someone gave the agent.
"use client"

import type { ReactNode } from "react"
import { ChevronRight, type LucideIcon } from "lucide-react"
import { Collapse } from "@/components/ui/Collapse"
import { holdInPlace } from "@/features/threads/holdInPlace"
import { cn } from "@/lib/utils"

interface ContextRowProps {
  icon: LucideIcon
  label: string
  open: boolean
  onToggle: () => void
  /** What the row folds out; null leaves a plain line without a toggle. */
  children: ReactNode
}

/** The dashed one-line row of context the harness changed or someone gave the agent, opening in place to its content. */
export function ContextRow({ icon: Icon, label, open, onToggle, children }: ContextRowProps) {
  const lineClass = "flex max-w-full items-center gap-1.5 rounded px-1 py-0.5 text-left"
  const icon = <Icon size={12} aria-hidden="true" className="shrink-0" />
  const text = <span className="truncate">{label}</span>
  return (
    <div className="my-2 border-y border-dashed border-divider py-1 text-xs text-ink-muted">
      {children === null ? <div className={lineClass}>{icon}{text}</div> : (
        <>
          <button
            type="button"
            aria-expanded={open}
            onClick={(event) => {
              holdInPlace(event.currentTarget)
              onToggle()
            }}
            className={cn(lineClass, "hover:text-ink")}
          >
            {icon}
            <ChevronRight size={12} aria-hidden="true" className={cn("shrink-0 transition-transform", open && "rotate-90")} />
            {text}
          </button>
          <Collapse open={open}><div className="mt-1 pl-5">{children}</div></Collapse>
        </>
      )}
    </div>
  )
}
