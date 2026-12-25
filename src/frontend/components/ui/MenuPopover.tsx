// A trigger with a dropdown menu, and what every menu of components/ui does with Escape.
// - An open menu is an escape layer (hooks/useEscapeLayer.ts): Escape closes it and nothing around it, e.g. its dialog
// - Pressed inside the menu's box, the key handlers there have it first; unhandled, `closeMenuOnEscape` ends it
// - The trigger must render one element and the menu be the one after it: placement and fading address the second child
// Used by the menus of the features; PillPopover shares `closeMenuOnEscape`.
"use client"

import { useCallback, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode, type RefObject } from "react"
import { animate, useReducedMotion } from "framer-motion"
import { useEscapeLayer, useEscapeWithin } from "@/hooks/useEscapeLayer"
import { useOutsidePress } from "@/hooks/useOutsidePress"
import { useTopLayer } from "@/hooks/useTopLayer"
import { cn } from "@/lib/utils"

/** How long a closed menu fades out before it unmounts. */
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

/** Open state of a trigger plus popover menu, closed by a mousedown outside `ref` and, with `escape`, by Escape. */
export function useMenuPopover({ escape = true }: { escape?: boolean } = {}): MenuPopoverState {
  const ref = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  const toggle = useCallback(() => setOpen((current) => !current), [])
  const close = useCallback(() => setOpen(false), [])
  useOutsidePress(ref, close, { active: open })
  const closesOnEscape = open && escape
  useEscapeLayer(close, closesOnEscape)
  // Registered second, so it lies on top: a key pressed in the box reaches the handlers there
  useEscapeWithin(ref, closesOnEscape)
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

/**
 * Opens a downward menu upward when it would run past the bottom of its scroll container or the viewport
 * and there is more room above, keeping its gap to the trigger. Runs before paint, so the menu never jumps.
 */
function useFlipUp(ref: RefObject<HTMLDivElement | null>, open: boolean) {
  useLayoutEffect(() => {
    const wrapper = ref.current
    const menu = wrapper?.children[1]
    if (!open || !wrapper || !(menu instanceof HTMLElement) || getComputedStyle(menu).position !== "absolute") return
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
  }, [ref, open])
}

/**
 * A trigger and its popover menu inside one `relative` wrapper, closed by an outside press or Escape, which puts the focus back on the trigger.
 *
 * - `trigger` renders the button, `children` the menu; both get the open state, so the menu decides how it appears (conditionally, or inside `AnimatePresence`)
 * - The menu, the element after the trigger, fades and rises from the trigger on mount (`motion-popover` in globals.css): up from a `bottom-full` menu, down otherwise
 * - On close the menu stays mounted for a short fade and sink back towards the trigger (`children` still gets `true` meanwhile), instantly under reduced motion
 * - A downward menu without room below in its scroll container or the viewport opens upward instead
 */
export function MenuPopover({ trigger, children, className }: {
  trigger: (open: boolean, toggle: () => void) => ReactNode
  children: (open: boolean, close: () => void) => ReactNode
  className?: string
}) {
  const { ref, open, toggle, close } = useMenuPopover()
  const reduceMotion = useReducedMotion()
  // `leaving`: the menu has just closed and fades out before it unmounts
  const [wasOpen, setWasOpen] = useState(open)
  const [leaving, setLeaving] = useState(false)
  if (wasOpen !== open) {
    setWasOpen(open)
    setLeaving(!open && !reduceMotion)
  }
  const shown = open || leaving
  useFlipUp(ref, shown)
  useTopLayer(ref, shown)
  useLayoutEffect(() => {
    const menu = ref.current?.children[1]
    if (!(menu instanceof HTMLElement)) return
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
  }, [ref, open, leaving])
  const closeToTrigger = () => {
    ref.current?.querySelector("button")?.focus()
    close()
  }
  return (
    <div ref={ref} data-menu-popover className={cn("relative", className)} onKeyDown={open ? (event) => closeMenuOnEscape(event, closeToTrigger) : undefined}>
      {trigger(open, toggle)}
      {children(shown, close)}
    </div>
  )
}
