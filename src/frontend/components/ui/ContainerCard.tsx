"use client"

import type { ReactNode } from "react"
import { Disclosure } from "@/components/ui/Disclosure"
import { ElevatedContainer } from "@/components/ui/ElevatedContainer"
import { cn } from "@/lib/utils"

/** A container's meta line: its stage and spend on a quiet line under the title and the description toggle. */
export function CardMeta({ stage, lead, trailing, trailingLabel }: {
  stage?: { label: string; failed: boolean }
  /** What kind the card is, before the stage. */
  lead?: ReactNode
  /** Preformatted spend at the right, e.g. tokens and cost. */
  trailing?: string | null
  trailingLabel: string
}) {
  if (!stage && !lead && !trailing) return null
  return (
    <div className="flex min-w-0 items-center gap-2 px-3 pb-1.5 pl-[1.625rem] text-[11px]">
      {lead}
      {stage && <span aria-label="Stage" className={cn("min-w-0 truncate", stage.failed ? "text-danger" : "text-ink-faint")}>{stage.label}</span>}
      {trailing && <span aria-label={trailingLabel} className="ml-auto shrink-0 tabular-nums text-ink-faint">{trailing}</span>}
    </div>
  )
}

/**
 * A card-shaped container in a column. Top to bottom: the title row (a button that opens and closes the container:
 * title left, truncating, `count` right), the description toggle, the meta line, then while open its content.
 */
export function Container({ label, icon, count, description, meta, defaultOpen, actions, aside, className, nodeId, onSelect, children }: {
  label: string
  /** Indicator above the title, e.g. what kind of thing the card is. */
  icon?: ReactNode
  count: string
  description: ReactNode
  meta: ReactNode
  defaultOpen: boolean
  /** Controls at the title row's right, shown on hover or focus. */
  actions?: ReactNode
  /** Drawn under the title row, e.g. a delete confirmation. */
  aside?: ReactNode
  className?: string
  /** Stamped as `data-node-id`, so a reference can find the card. */
  nodeId?: string
  /** Without `children`: the title row is a button that calls it, e.g. to open a detail elsewhere. */
  onSelect?: () => void
  children?: ReactNode
}) {
  return (
    <ElevatedContainer role="group" aria-label={label} data-node-id={nodeId}
      className={cn("min-w-0 rounded-xl border border-divider/40 shadow-[var(--shadow-md)]", className)}>
      {icon && <div className="px-3 pl-[1.625rem] pt-2.5">{icon}</div>}
      <Disclosure
        defaultOpen={defaultOpen}
        actions={actions}
        onSelect={onSelect}
        summaryClassName={cn("h-auto items-baseline rounded-xl px-3 pb-1", icon ? "pt-1" : "pt-2.5")}
        summary={
          <>
            <span className="min-w-0 flex-1 break-words text-xs font-semibold text-ink">{label}</span>
            <span aria-label="Progress" className="shrink-0 text-[11px] tabular-nums text-ink-faint">{count}</span>
          </>
        }
        between={
          <>
            {aside}
            {description && <div className="px-3 pl-[1.625rem]">{description}</div>}
            {meta}
          </>
        }
      >
        {children && <div className="flex min-w-0 flex-col gap-2 px-2 pb-2">{children}</div>}
      </Disclosure>
    </ElevatedContainer>
  )
}
