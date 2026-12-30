// The dashed row that folds out context the harness changed or someone gave the agent, and what keeps a row at its place while it opens.
"use client"

import type { ReactNode } from "react"
import { ChevronRight, type LucideIcon } from "lucide-react"
import { Collapse } from "@/components/ui/Collapse"
import { cn } from "@/lib/utils"

const HOLD_MS = 600

/**
 * Keeps `element` at its place on screen while content above it opens or closes, by moving its scroll container frame by
 * frame until the layout settles; a wheel, touch or key of the reader ends it.
 */
export function holdInPlace(element: HTMLElement) {
  let root: HTMLElement | null = element.parentElement
  while (root && !/(auto|scroll)/.test(getComputedStyle(root).overflowY)) root = root.parentElement
  if (!root || typeof requestAnimationFrame === "undefined") return
  const scroller = root
  const top = element.getBoundingClientRect().top
  const end = performance.now() + HOLD_MS
  let stopped = false
  const stop = () => { stopped = true }
  const events = ["wheel", "touchstart", "keydown"] as const
  for (const name of events) scroller.addEventListener(name, stop, { passive: true, once: true })
  const step = () => {
    const shift = element.getBoundingClientRect().top - top
    if (!stopped && shift !== 0) scroller.scrollTop += shift
    if (!stopped && performance.now() < end) requestAnimationFrame(step)
    else for (const name of events) scroller.removeEventListener(name, stop)
  }
  requestAnimationFrame(step)
}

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
