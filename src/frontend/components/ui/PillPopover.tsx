// Pill trigger with an animated popover panel: Escape closes the open panel and nothing around it, e.g. its dialog.

"use client"

import { AnimatePresence, motion, useReducedMotion } from "framer-motion"
import { useCallback, useLayoutEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import { createPortal } from "react-dom"
import { closeMenuOnEscape } from "@/components/ui/MenuPopover"
import { useMenuEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { useIsHydrated } from "@/hooks/useIsHydrated"
import { useTopLayer } from "@/hooks/useTopLayer"
import { cn } from "@/lib/utils"

/** Raised card look shared by the panel and anything shown beside it. */
export const surfaceClass = "rounded-xl bg-surface shadow-[var(--shadow-lg),var(--inner-highlight)]"

const POPOVER_ENTER = { duration: 0.16, ease: "easeOut" } as const
const POPOVER_EXIT = { duration: 0.1, ease: "easeIn" } as const
const INSTANT = { duration: 0 } as const

const closeNothing = () => {}

/** Viewport gap kept by a centred panel clamped to an edge. */
const VIEWPORT_MARGIN_PX = 8

/** Left edge centring a panel on `anchorCenter`, clamped inside the viewport. */
export function centredPanelLeft(anchorCenter: number, panelWidth: number, viewportWidth: number, margin = VIEWPORT_MARGIN_PX): number {
  const rightmostLeft = viewportWidth - margin - panelWidth
  return Math.max(margin, Math.min(anchorCenter - panelWidth / 2, rightmostLeft))
}

export interface PillPopoverState {
  open: boolean
  show: () => void
  close: () => void
  rootRef: RefObject<HTMLDivElement | null>
  triggerRef: RefObject<HTMLButtonElement | null>
  panelRef: RefObject<HTMLDivElement | null>
}

/** Open state of a `PillPopover`: a press outside its trigger and panel or Escape closes it, closing puts focus inside the panel back on the trigger, then runs `onClose`. */
export function usePillPopover(onClose: () => void = closeNothing): PillPopoverState {
  const [open, setOpen] = useState(false)
  const rootRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)
  const close = useCallback(() => {
    // Focus inside the closing panel goes back to the trigger instead of the page
    if (panelRef.current?.contains(document.activeElement)) triggerRef.current?.focus()
    setOpen(false)
    onClose()
  }, [onClose])
  const show = useCallback(() => setOpen(true), [])
  // The panel may sit in a portal, outside the root
  useEventListener("document", "mousedown", (event) => {
    const target = event.target as Node
    if (!rootRef.current?.contains(target) && !panelRef.current?.contains(target)) close()
  }, { active: open })
  useMenuEscapeLayer([rootRef, panelRef], close, open)
  return { open, show, close, rootRef, triggerRef, panelRef }
}

/** Where a panel at its trigger lies, and the height free there. */
type PanelAnchor = CSSProperties & { "--panel-space": string }

/** Between trigger and panel, and between panel and window edge. */
const PANEL_GAP = 8

/**
 * Where the panel renders, and which edge of the trigger it lines up with (default "start").
 *
 * - No `portal`: beside the trigger in the DOM
 * - "trigger": in `document.body`, placed at the trigger, or at the element around it that matches `anchor`; `--panel-space` holds the height free there, for a `max-h` of a long panel
 * - "docked": in `document.body`, placed by `panelClassName` alone
 */
type PanelPlacement =
  | { portal?: undefined; align?: "start" | "end"; anchor?: undefined }
  | { portal: "trigger"; align?: "start" | "end" | "center"; anchor?: string }
  | { portal: "docked"; align?: undefined; anchor?: undefined }

/** Pill trigger toggling an animated panel above or below it, `children` fill the panel. */
export function PillPopover({
  popover, triggerLabel, triggerContent, triggerClassName, disabled, label, placement = "above", align = "start", panelClassName, onKeyDown, portal, anchor: anchorSelector, children,
}: PanelPlacement & {
  popover: PillPopoverState
  /** Accessible name of the trigger, `label` that of the panel. */
  triggerLabel: string
  triggerContent: ReactNode
  triggerClassName?: string
  disabled?: boolean
  label: string
  placement?: "above" | "below"
  panelClassName?: string
  /** Keys pressed on the trigger or inside the panel. */
  onKeyDown?: (event: KeyboardEvent<HTMLDivElement>) => void
  children: ReactNode
}) {
  const { open, show, close, rootRef, triggerRef, panelRef } = popover
  const reduceMotion = useReducedMotion()
  const hidden = { opacity: 0, y: placement === "below" ? -4 : 4, scale: 0.98 }
  const [anchor, setAnchor] = useState<PanelAnchor | null>(null)
  const placeAnchor = useCallback(() => {
    const trigger = triggerRef.current
    if (!trigger) return
    const anchorElement = (anchorSelector && trigger.closest(anchorSelector)) || trigger
    const box = anchorElement.getBoundingClientRect()
    const panelWidth = panelRef.current?.offsetWidth ?? 0
    const edge = align === "end" ? { right: window.innerWidth - box.right }
      : align === "center" ? { left: centredPanelLeft(box.left + box.width / 2, panelWidth, window.innerWidth) }
      : { left: box.left }
    const space = (placement === "below" ? window.innerHeight - box.bottom : box.top) - 2 * PANEL_GAP
    const place = placement === "below" ? { top: box.bottom + PANEL_GAP } : { bottom: window.innerHeight - box.top + PANEL_GAP }
    setAnchor({ ...edge, ...place, "--panel-space": `${space}px` })
  }, [placement, align, anchorSelector, triggerRef, panelRef])
  const atTrigger = portal === "trigger"
  useLayoutEffect(() => { if (atTrigger && open) placeAnchor() }, [atTrigger, open, placeAnchor])
  // A centred panel is placed by its width: again once it has mounted, and whenever its content changes it
  const isPanelMounted = anchor !== null
  useLayoutEffect(() => {
    const panel = panelRef.current
    if (!atTrigger || !open || align !== "center" || !isPanelMounted || !panel) return
    placeAnchor()
    const observer = new ResizeObserver(placeAnchor)
    observer.observe(panel)
    return () => observer.disconnect()
  }, [atTrigger, open, align, isPanelMounted, placeAnchor, panelRef])
  useEventListener("window", "resize", placeAnchor, { active: atTrigger && open })
  useTopLayer(rootRef, panelRef, open && !portal)
  const isHydrated = useIsHydrated()
  const panel = <AnimatePresence>{open && (!atTrigger || anchor) && <motion.div
    ref={panelRef}
    role="dialog"
    aria-label={label}
    initial={hidden}
    animate={{ opacity: 1, y: 0, scale: 1 }}
    exit={{ ...hidden, transition: reduceMotion ? INSTANT : POPOVER_EXIT }}
    transition={reduceMotion ? INSTANT : POPOVER_ENTER}
    style={atTrigger ? anchor ?? undefined : undefined}
    className={cn(
      "flex w-64 flex-col",
      portal ? "fixed z-[85]" : cn("absolute z-50", align === "end" ? "right-0" : "left-0"),
      surfaceClass,
      placement === "below" ? (align === "end" ? "origin-top-right" : "origin-top") : (align === "end" ? "origin-bottom-right" : "origin-bottom"),
      !portal && (placement === "below" ? "top-full mt-2" : "bottom-full mb-2"),
      panelClassName,
    )}
  >{children}</motion.div>}</AnimatePresence>
  // A portaled panel's keys arrive here too: React bubbles them through the component tree
  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    onKeyDown?.(event)
    if (open) closeMenuOnEscape(event, close)
  }
  return <div ref={rootRef} onKeyDown={handleKeyDown} className="relative min-w-0">
    <button
      ref={triggerRef}
      type="button"
      disabled={disabled}
      onClick={() => open ? close() : show()}
      aria-label={triggerLabel}
      aria-haspopup="dialog"
      aria-expanded={open}
      className={cn("flex h-7 min-w-0 items-center gap-1.5 rounded-full px-3 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline-none disabled:pointer-events-none disabled:opacity-50", open && "text-ink", triggerClassName)}
    >
      {triggerContent}
    </button>
    {/* Portals only on the client, the server render has no `document` */}
    {portal ? isHydrated && createPortal(panel, document.body) : panel}
  </div>
}
