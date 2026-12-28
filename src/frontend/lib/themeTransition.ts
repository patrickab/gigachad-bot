// Switches the app's colors with an animation: the new palette reveals itself from the viewport's center.
import { prefersReducedMotion } from "@/lib/utils"

let queuedSwitches: Promise<void> = Promise.resolve()

/**
 * Apply a color change with the reveal, after one still running; at once without View Transitions or with reduced motion.
 *
 * `applyColors` must update the DOM synchronously (wrap React state in `flushSync`).
 */
export function switchColors(applyColors: () => void) {
  if (!document.startViewTransition || prefersReducedMotion()) {
    applyColors()
    return
  }
  queuedSwitches = queuedSwitches.then(() => bloom(applyColors))
}

function bloom(applyColors: () => void): Promise<void> {
  const root = document.documentElement
  const radius = Math.hypot(window.innerWidth / 2, window.innerHeight / 2)
  root.style.setProperty("--theme-radius", `${radius}px`)
  root.classList.add("theme-transition")
  const transition = document.startViewTransition(applyColors)
  void transition.ready.catch(() => {})
  return transition.finished.catch(() => {}).finally(() => {
    root.classList.remove("theme-transition")
    root.style.removeProperty("--theme-radius")
  })
}
