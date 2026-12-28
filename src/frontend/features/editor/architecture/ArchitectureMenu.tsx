// The controls around the architecture diagram: its popover menu, which stays inside whatever clips it, the menu's items and a text button.
"use client"

import { useLayoutEffect, useRef, type ButtonHTMLAttributes, type ReactNode } from "react"
import { Check, type LucideIcon } from "lucide-react"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { cn } from "@/lib/utils"

const EDGE_MARGIN_PX = 8

type ButtonProps = Omit<ButtonHTMLAttributes<HTMLButtonElement>, "type">

/** The part of the viewport no ancestor of `element` clips, from left to right. */
function visibleSpan(element: HTMLElement): { left: number; right: number } {
  let left = 0
  let right = window.innerWidth
  for (let node = element.parentElement; node; node = node.parentElement) {
    if (getComputedStyle(node).overflowX === "visible") continue
    const rect = node.getBoundingClientRect()
    left = Math.max(left, rect.left)
    right = Math.min(right, rect.right)
  }
  return { left, right }
}

function MenuPanel({ label, align, children }: { label: string; align: "left" | "right"; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null)
  // `offsetWidth`, as the entrance animation scales the menu's rect
  useLayoutEffect(() => {
    const menu = ref.current
    const anchor = menu?.parentElement?.getBoundingClientRect()
    if (!menu || !anchor) return
    const span = visibleSpan(menu)
    const alignedLeft = align === "left" ? anchor.left : anchor.right - menu.offsetWidth
    const rightmostLeft = span.right - EDGE_MARGIN_PX - menu.offsetWidth
    const left = Math.max(span.left + EDGE_MARGIN_PX, Math.min(alignedLeft, rightmostLeft))
    menu.style.left = `${left - anchor.left}px`
  }, [align])
  return (
    <div ref={ref} role="menu" aria-label={label}
      className="absolute top-full z-20 mt-1 w-max min-w-36 max-w-[calc(100vw-1rem)] rounded-lg bg-surface-elevated p-1 shadow-[var(--shadow-md)]">
      {children}
    </div>
  )
}

/** A trigger button and the popover menu under it, closed by an outside press or Escape. */
export function ArchitectureMenu({ label, trigger, align, className, children }: {
  label: string
  trigger: (open: boolean, toggle: () => void) => ReactNode
  /** Which edge of the trigger the menu lines up with, where there is room. */
  align: "left" | "right"
  className?: string
  children: (close: () => void) => ReactNode
}) {
  return (
    <MenuPopover className={className} trigger={trigger}>
      {(open, close) => open && <MenuPanel label={label} align={align}>{children(close)}</MenuPanel>}
    </MenuPopover>
  )
}

/** One row of an `ArchitectureMenu`. Given `checked`, it is one choice of several. */
export function ArchitectureMenuItem({ checked, className, children, ...props }: ButtonProps & { checked?: boolean }) {
  const isChoice = checked !== undefined
  return (
    <button {...props} type="button" role={isChoice ? "menuitemradio" : "menuitem"} aria-checked={checked}
      className={cn("flex min-h-7 w-full items-center gap-2 rounded-md px-2 py-1 text-left text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:bg-hover focus-visible:text-ink focus-visible:-outline-offset-1 disabled:pointer-events-none disabled:opacity-50 pointer-coarse:min-h-11 pointer-coarse:text-sm", checked && "text-ink", className)}>
      {children}
      {isChoice && <Check aria-hidden className={cn("ml-auto h-3.5 w-3.5 shrink-0", !checked && "invisible")} />}
    </button>
  )
}

/** A button with a visible label; `iconOnly` keeps the label for assistive tech alone. */
export function ArchitectureButton({ icon: Icon, label, iconOnly = false, raised = false, className, ...props }: Omit<ButtonProps, "children"> & {
  icon?: LucideIcon
  label: string
  iconOnly?: boolean
  /** Bordered, for a button that stands alone. */
  raised?: boolean
}) {
  return (
    <button {...props} type="button"
      className={cn("flex min-h-7 shrink-0 items-center justify-center gap-1.5 rounded-full px-2 text-xs text-ink-subtle transition-colors hover:bg-hover hover:text-ink aria-expanded:bg-hover aria-expanded:text-ink aria-pressed:bg-hover aria-pressed:text-ink pointer-coarse:min-h-11 pointer-coarse:min-w-11",
        raised && "border border-divider bg-surface-elevated px-3 font-medium text-ink-muted", className)}>
      {Icon && <Icon aria-hidden className="h-3.5 w-3.5" />}
      <span className={cn(iconOnly && "sr-only")}>{label}</span>
    </button>
  )
}
