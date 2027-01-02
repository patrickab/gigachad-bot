// A menu of plain actions at its trigger: it stays inside the window, opens with its first row focused and moves between rows with the arrow keys.
"use client"

import { useEffect, useLayoutEffect, useRef, type ButtonHTMLAttributes, type KeyboardEvent, type ReactNode } from "react"
import { Check } from "lucide-react"
import { MenuPopover } from "@/components/ui/MenuPopover"
import { cn, moveFocus } from "@/lib/utils"

const EDGE_MARGIN_PX = 8
const ENABLED_ITEMS = "[role^=menuitem]:not(:disabled)"

interface PanelProps {
  label: string
  /** How the menu lines up with the trigger, where there is room. */
  align: "left" | "center" | "right"
  /** Opens above the trigger instead of under it. */
  opensUp?: boolean
  /** Look of the menu's panel where it differs from the usual one. */
  className?: string
}

function MenuPanel({ label, align, opensUp = false, className, children }: PanelProps & { children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null)
  // `offsetWidth`, as the entrance animation scales the menu's rect. `offsetParent`, as the menu's parent has no box
  useLayoutEffect(() => {
    const menu = ref.current
    const anchor = menu?.offsetParent?.getBoundingClientRect()
    if (!menu || !anchor) return
    const spareWidth = anchor.width - menu.offsetWidth
    const alignedLeft = anchor.left + { left: 0, center: spareWidth / 2, right: spareWidth }[align]
    const rightmostLeft = window.innerWidth - EDGE_MARGIN_PX - menu.offsetWidth
    const left = Math.max(EDGE_MARGIN_PX, Math.min(alignedLeft, rightmostLeft))
    menu.style.left = `${left - anchor.left}px`
  }, [align])
  useEffect(() => { ref.current?.querySelector<HTMLElement>(ENABLED_ITEMS)?.focus() }, [])
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return
    moveFocus(event, ENABLED_ITEMS, event.key === "ArrowDown" ? 1 : -1)
  }
  return (
    <div ref={ref} role="menu" aria-label={label} onKeyDown={onKeyDown}
      className={cn("absolute z-20 w-max min-w-36 max-w-[calc(100vw-1rem)] rounded-lg bg-surface-elevated p-1 shadow-[var(--shadow-md)]",
        opensUp ? "bottom-full mb-2" : "top-full mt-1", className)}>
      {children}
    </div>
  )
}

/** A trigger button and its menu of `ActionMenuItem`s, closed by an outside press or Escape. */
export function ActionMenu({ trigger, children, ...panel }: PanelProps & {
  trigger: (open: boolean, toggle: () => void) => ReactNode
  children: (close: () => void) => ReactNode
}) {
  return (
    <MenuPopover className="flex" trigger={trigger}>
      {(open, close) => open && <MenuPanel {...panel}>{children(close)}</MenuPanel>}
    </MenuPopover>
  )
}

/** One row of an `ActionMenu`. Given `checked`, it is one choice of several. */
export function ActionMenuItem({ checked, className, children, ...props }: Omit<ButtonHTMLAttributes<HTMLButtonElement>, "type"> & { checked?: boolean }) {
  const isChoice = checked !== undefined
  return (
    <button type="button" role={isChoice ? "menuitemradio" : "menuitem"} aria-checked={checked} {...props}
      className={cn("flex min-h-7 w-full items-center gap-2 rounded-md px-2 py-1 text-left text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:bg-hover focus-visible:text-ink focus-visible:-outline-offset-1 disabled:pointer-events-none disabled:opacity-50 pointer-coarse:min-h-11 pointer-coarse:text-sm", checked && "text-ink", className)}>
      {children}
      {isChoice && <Check aria-hidden className={cn("ml-auto h-3.5 w-3.5 shrink-0", !checked && "invisible")} />}
    </button>
  )
}
