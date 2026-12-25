// Lifts an open menu into the browser's top layer, so that no floating view (components/ui/snap-view) covers it, whatever the menu's bar lies under.
// - The menu stays where it is in the DOM: key scopes, outside presses and focus work as before
// - Its own classes place it first; that place relative to `wrapper` is then kept in window coordinates, also while something scrolls
// - Left alone: a menu that is not placed absolutely in `wrapper`, one under CSS zoom, a browser without popovers
// Used by MenuPopover and PillPopover; a menu portalled to the page needs none.
import { useLayoutEffect, type RefObject } from "react"

const SIDES = ["top", "bottom", "left", "right"] as const

/** Keep the menu, the second child of `wrapper` after its trigger, above everything while `open`. Call it after whatever else places the menu. */
export function useTopLayer(wrapper: RefObject<HTMLElement | null>, open: boolean) {
  useLayoutEffect(() => {
    const anchor = wrapper.current
    const menu = anchor?.children[1]
    if (!open || !anchor || !(menu instanceof HTMLElement) || typeof menu.showPopover !== "function") return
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
  }, [wrapper, open])
}
