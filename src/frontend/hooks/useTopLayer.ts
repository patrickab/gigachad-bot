// Lifts an open menu into the browser's top layer, so that nothing covers it or cuts it off, while it stays where it is in the DOM.
import { useLayoutEffect, type RefObject } from "react"

const SIDES = ["top", "bottom", "left", "right"] as const

/**
 * Lift `menu` above everything at the place it has now, and keep it there relative to `anchor` while something scrolls.
 * Returns the undo, nothing for a menu left alone: one not placed absolutely in `anchor`, one under CSS zoom, a browser without popovers.
 */
export function liftToTopLayer(anchor: HTMLElement, menu: HTMLElement): (() => void) | undefined {
  if (typeof menu.showPopover !== "function") return
  if (menu.offsetParent !== anchor || getComputedStyle(menu).position !== "absolute" || (menu.currentCSSZoom ?? 1) !== 1) return
  // Layout offsets: an entrance animation already moves the menu's rect
  const { offsetLeft: left, offsetTop: top, offsetWidth: width, offsetHeight: height } = menu
  const opensUp = top < 0
  const alignsRight = Math.abs(left + width - anchor.offsetWidth) <= 1 && left !== 0
  const { color, overflow } = getComputedStyle(menu)
  // The browser gives a popover a colour and scrolling of its own
  const held: Record<string, string> = { position: "fixed", margin: "0", width: `${width}px`, color, overflow }
  const saved = [...Object.keys(held), ...SIDES].map((name) => [name, menu.style.getPropertyValue(name)] as const)
  const place = () => {
    const box = anchor.getBoundingClientRect()
    // Held at the edge next to the trigger, so a menu that fills later grows away from it
    const sides: Record<(typeof SIDES)[number], string> = {
      top: opensUp ? "auto" : `${box.top + top}px`,
      bottom: opensUp ? `${window.innerHeight - box.top - top - height}px` : "auto",
      left: alignsRight ? "auto" : `${box.left + left}px`,
      right: alignsRight ? `${window.innerWidth - box.left - left - width}px` : "auto",
    }
    for (const side of SIDES) menu.style.setProperty(side, sides[side])
  }
  for (const [name, value] of Object.entries(held)) menu.style.setProperty(name, value)
  place()
  menu.setAttribute("popover", "manual")
  menu.showPopover()
  window.addEventListener("scroll", place, { capture: true, passive: true })
  window.addEventListener("resize", place)
  return () => {
    window.removeEventListener("scroll", place, { capture: true })
    window.removeEventListener("resize", place)
    menu.removeAttribute("popover")
    for (const [name, value] of saved) menu.style.setProperty(name, value)
  }
}

/** Keep a menu its own classes place in `anchorRef` above everything while `open`. */
export function useTopLayer(anchorRef: RefObject<HTMLElement | null>, menuRef: RefObject<HTMLElement | null>, open: boolean) {
  useLayoutEffect(() => {
    if (!open || !anchorRef.current || !menuRef.current) return
    return liftToTopLayer(anchorRef.current, menuRef.current)
  }, [anchorRef, menuRef, open])
}
