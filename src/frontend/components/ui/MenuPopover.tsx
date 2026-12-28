// A trigger with a dropdown menu: Escape closes the open menu and nothing around it, e.g. its dialog.
"use client"

import { useCallback, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import { animate, useReducedMotion } from "framer-motion"
import { useMenuEscapeLayer } from "@/hooks/useEscapeLayer"
import { useOutsidePress } from "@/hooks/useOutsidePress"
import { liftToTopLayer } from "@/hooks/useTopLayer"
import { cn } from "@/lib/utils"

const MENU_EXIT_S = 0.12

/** Handles a key pressed inside an open menu's box: Escape runs `close` and reaches nothing around the menu. */
export function closeMenuOnEscape(event: KeyboardEvent, close: () => void) {
  if (event.key !== "Escape") return
  event.preventDefault()
  event.stopPropagation()
  close()
}

interface MenuPopoverState {
  /** Wraps the trigger and the menu; a press outside it closes the menu. */
  ref: RefObject<HTMLDivElement | null>
  open: boolean
  toggle: () => void
  close: () => void
}

/** Open state of a trigger and its menu, closed by a press outside `ref` and, with `escape`, by Escape. */
export function useMenuPopover({ escape = true }: { escape?: boolean } = {}): MenuPopoverState {
  const ref = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  const toggle = useCallback(() => setOpen((current) => !current), [])
  const close = useCallback(() => setOpen(false), [])
  useOutsidePress(ref, close, { active: open })
  useMenuEscapeLayer([ref], close, open && escape)
  return { ref, open, toggle, close }
}

/** The bottom and top edges a menu inside `wrapper` may use: the viewport, narrowed by every scrolling or clipping ancestor. */
function visibleBand(wrapper: HTMLElement): { top: number; bottom: number } {
  let top = 0
  let bottom = window.innerHeight
  for (let node = wrapper.parentElement; node; node = node.parentElement) {
    if (getComputedStyle(node).overflowY === "visible") continue
    const rect = node.getBoundingClientRect()
    top = Math.max(top, rect.top)
    bottom = Math.min(bottom, rect.bottom)
  }
  return { top, bottom }
}

/** Opens a downward menu upward when it has no room below and more above, keeping its gap to the trigger. Returns the undo, nothing for a menu left as it is. */
function flipUpWithoutRoom(wrapper: HTMLElement, menu: HTMLElement): (() => void) | undefined {
  if (getComputedStyle(menu).position !== "absolute") return
  // Layout offsets, not the menu's rect: the entrance animation already shifts and scales it.
  const anchor = wrapper.getBoundingClientRect()
  const gap = menu.offsetTop - wrapper.offsetHeight
  if (gap < 0) return
  const band = visibleBand(wrapper)
  if (anchor.bottom + gap + menu.offsetHeight <= band.bottom || anchor.top - band.top <= band.bottom - anchor.bottom) return
  const flipped: Record<string, string> = {
    top: "auto",
    bottom: `calc(100% + ${gap}px)`,
    "margin-top": "0",
    "transform-origin": "bottom",
    "--motion-popover-shift": "4px",
  }
  const saved = Object.keys(flipped).map((name) => [name, menu.style.getPropertyValue(name)] as const)
  for (const [name, value] of Object.entries(flipped)) menu.style.setProperty(name, value)
  return () => {
    for (const [name, value] of saved) menu.style.setProperty(name, value)
  }
}

/** The menu a `MenuPopover` holds in its slot, null while it renders none. */
function menuIn(slot: HTMLElement | null): HTMLElement | null {
  const menu = slot?.firstElementChild
  return menu instanceof HTMLElement ? menu : null
}

/** Places the menu while `shown`: on the side with room, above everything else on the page. */
function useMenuPlacement(wrapperRef: RefObject<HTMLElement | null>, slotRef: RefObject<HTMLElement | null>, shown: boolean) {
  useLayoutEffect(() => {
    const wrapper = wrapperRef.current
    const menu = menuIn(slotRef.current)
    if (!shown || !wrapper || !menu) return
    const undoFlip = flipUpWithoutRoom(wrapper, menu)
    // After the flip: the lift keeps the place it finds
    const undoLift = liftToTopLayer(wrapper, menu)
    return () => {
      undoLift?.()
      undoFlip?.()
    }
  }, [wrapperRef, slotRef, shown])
}

/**
 * A trigger and its popover menu, closed by an outside press or Escape, which puts the focus back on the trigger.
 *
 * - `children` renders the menu as one element placed `absolute` next to the trigger; it still gets `true` while the closed menu fades out
 * - A downward menu without room below in its scroll container or the viewport opens upward instead
 */
export function MenuPopover({ trigger, children, className }: {
  trigger: (open: boolean, toggle: () => void) => ReactNode
  children: (open: boolean, close: () => void) => ReactNode
  className?: string
}) {
  const { ref, open, toggle, close } = useMenuPopover()
  const slotRef = useRef<HTMLDivElement>(null)
  const reduceMotion = useReducedMotion()
  const [wasOpen, setWasOpen] = useState(open)
  const [leaving, setLeaving] = useState(false)
  if (wasOpen !== open) {
    setWasOpen(open)
    setLeaving(!open && !reduceMotion)
  }
  const shown = open || leaving
  useMenuPlacement(ref, slotRef, shown)
  useLayoutEffect(() => {
    const menu = menuIn(slotRef.current)
    if (!menu) return
    if (open) {
      // Reopened mid-fade: hand the menu back to its own entrance
      menu.style.removeProperty("opacity")
      menu.style.removeProperty("transform")
      return
    }
    if (!leaving) return
    const up = menu.classList.contains("bottom-full") || !["", "auto"].includes(menu.style.bottom)
    const fade = animate(menu, { opacity: 0, y: up ? 4 : -4, scale: 0.98 }, { duration: MENU_EXIT_S, ease: "easeIn" })
    // The timer, not the animation, unmounts the menu: it also runs where nothing animates
    const done = setTimeout(() => setLeaving(false), MENU_EXIT_S * 1000 + 30)
    return () => {
      fade.stop()
      clearTimeout(done)
    }
  }, [open, leaving])
  const closeToTrigger = () => {
    ref.current?.querySelector("button")?.focus()
    close()
  }
  return (
    <div ref={ref} className={cn("relative", className)} onKeyDown={open ? (event) => closeMenuOnEscape(event, closeToTrigger) : undefined}>
      {trigger(open, toggle)}
      <div ref={slotRef} data-menu-popover className="contents">{children(shown, close)}</div>
    </div>
  )
}
