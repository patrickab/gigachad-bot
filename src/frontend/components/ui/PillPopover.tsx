// Pill trigger with an animated popover panel, inline or portaled to `document.body` at the trigger.
// Traps: a portaled panel is positioned from the trigger's rect, measured on open and on resize;
// `align="center"` also needs the panel's own width, so it is placed again once the panel has mounted.
// An open popover is an escape layer (hooks/useEscapeLayer.ts): Escape closes it and nothing around it. Pressed on the
// trigger or in the panel, portaled or not, the key handlers there have it first.
// Used by the pickers and popovers in features/pi and by CommandPicker and PopoverSelector.

"use client"

import { AnimatePresence, motion, useReducedMotion } from "framer-motion"
import { useCallback, useLayoutEffect, useRef, useState, useSyncExternalStore, type CSSProperties, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import { createPortal } from "react-dom"
import { closeMenuOnEscape } from "@/components/ui/MenuPopover"
import { useEscapeLayer, useEscapeWithin } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { useTopLayer } from "@/hooks/useTopLayer"
import { cn } from "@/lib/utils"

/** Raised card look shared by the panel and anything shown beside it. */
export const surfaceClass = "rounded-xl bg-surface shadow-[var(--shadow-lg),var(--inner-highlight)]"

/** Popover motion: fades in and grows out of its trigger, leaves faster; instant under reduced motion. */
const POPOVER_ENTER = { duration: 0.16, ease: "easeOut" } as const
const POPOVER_EXIT = { duration: 0.1, ease: "easeIn" } as const
const INSTANT = { duration: 0 } as const

/** The client flag never changes, nothing to subscribe to. */
const subscribeNothing = () => () => {}
const closeNothing = () => {}

/** Viewport gap kept by a centred panel clamped to an edge. */
const VIEWPORT_MARGIN_PX = 8

/** Left edge centring a panel on `anchorCenter`, clamped inside the viewport with a margin. */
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
  useEscapeLayer(close, open)
  // Registered after it, so they lie on top: a key pressed in these boxes reaches the handlers there
  useEscapeWithin(rootRef, open)
  useEscapeWithin(panelRef, open)
  return { open, show, close, rootRef, triggerRef, panelRef }
}

/** Where a panel at its trigger lies, and the height free there. */
type PanelAnchor = CSSProperties & { "--panel-space": string }

/** Between trigger and panel, and between panel and window edge. */
const PANEL_GAP = 8

/** Pill trigger toggling an animated panel above or below it, `children` fill the panel.
 *
 * Attributes
 * ----------
 * popover : PillPopoverState
 *     From `usePillPopover`, owned by the caller so its content can close the panel.
 * triggerLabel : string
 *     Accessible name of the trigger, e.g. `Model: Claude Opus 5`.
 * label : string
 *     Accessible name of the panel.
 * panelClassName : string | undefined
 *     Extra panel classes, e.g. a width.
 * onKeyDown : ((event: KeyboardEvent<HTMLDivElement>) => void) | undefined
 *     Keys pressed on the trigger or inside the panel.
 * portal : "trigger" | "docked" | undefined
 *     Set -> the panel renders in `document.body` (`fixed`, z-85), above the floating views and layers the top bar sits under.
 *     "trigger" -> placed at the trigger; `--panel-space` holds the height free there, for a `max-h` of a long panel.
 *     "docked" -> placed by `panelClassName` alone.
 * align : "start" | "end" | "center"
 *     Which trigger edge the panel lines up with: "start" (default) its left, "end" its right, for a trigger at the right of a bar.
 *     "center" -> centred on the trigger, clamped inside the viewport; needs `portal="trigger"`.
 */
export function PillPopover({
  popover, triggerLabel, triggerContent, triggerClassName, disabled, label, placement = "above", align = "start", panelClassName, onKeyDown, portal, children,
}: {
  popover: PillPopoverState
  triggerLabel: string
  triggerContent: ReactNode
  triggerClassName?: string
  /** The trigger opens nothing. */
  disabled?: boolean
  label: string
  placement?: "above" | "below"
  align?: "start" | "end" | "center"
  panelClassName?: string
  onKeyDown?: (event: KeyboardEvent<HTMLDivElement>) => void
  portal?: "trigger" | "docked"
  children: ReactNode
}) {
  const { open, show, close, rootRef, triggerRef, panelRef } = popover
  const reduceMotion = useReducedMotion()
  // Rises from the trigger: up when shown above it, down when shown below it
  const hidden = { opacity: 0, y: placement === "below" ? -4 : 4, scale: 0.98 }
  // A portaled panel takes the trigger's place in the window, measured as it opens and on every resize
  const [anchor, setAnchor] = useState<PanelAnchor | null>(null)
  const placeAnchor = useCallback(() => {
    const box = triggerRef.current?.getBoundingClientRect()
    if (!box) return
    const panelWidth = panelRef.current?.offsetWidth ?? 0
    const edge = align === "end" ? { right: window.innerWidth - box.right }
      : align === "center" ? { left: centredPanelLeft(box.left + box.width / 2, panelWidth, window.innerWidth) }
      : { left: box.left }
    const space = (placement === "below" ? window.innerHeight - box.bottom : box.top) - 2 * PANEL_GAP
    const place = placement === "below" ? { top: box.bottom + PANEL_GAP } : { bottom: window.innerHeight - box.top + PANEL_GAP }
    setAnchor({ ...edge, ...place, "--panel-space": `${space}px` })
  }, [placement, align, triggerRef, panelRef])
  const atTrigger = portal === "trigger"
  useLayoutEffect(() => { if (atTrigger && open) placeAnchor() }, [atTrigger, open, placeAnchor])
  // A centred panel is measured once it has mounted, so it is placed again then
  const isPanelMounted = anchor !== null
  useLayoutEffect(() => { if (atTrigger && open && align === "center" && isPanelMounted) placeAnchor() }, [atTrigger, open, align, isPanelMounted, placeAnchor])
  useEventListener("window", "resize", placeAnchor, { active: atTrigger && open })
  useTopLayer(rootRef, open && !portal)
  const isClient = useSyncExternalStore(subscribeNothing, () => true, () => false)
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
    {portal ? isClient && createPortal(panel, document.body) : panel}
  </div>
}
