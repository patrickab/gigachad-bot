// Switches the app's colors with an animation: the new palette reveals itself from the viewport's center.
let activeTransition: ViewTransition | undefined
let queuedSwitches: Promise<void> = Promise.resolve()

/** Run `callback` once the running color switch shows its reveal, at once without one. Returns the cancel. */
// For cross-origin frames: Chrome paints them while it holds the page, so recolored earlier they would show too soon
export function afterColorReveal(callback: () => void): () => void {
  const transition = activeTransition
  if (!transition) {
    callback()
    return () => {}
  }
  let isCancelled = false
  void transition.ready.catch(() => {}).then(() => {
    if (!isCancelled) callback()
  })
  return () => { isCancelled = true }
}

/**
 * Apply a color change with the reveal, after one still running; at once without View Transitions or with reduced motion.
 *
 * `applyColors` must update the DOM synchronously (wrap React state in `flushSync`).
 */
export function switchColors(applyColors: () => void) {
  if (!document.startViewTransition || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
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
  activeTransition = transition
  void transition.ready.catch(() => {})
  return transition.finished.catch(() => {}).finally(() => {
    activeTransition = undefined
    root.classList.remove("theme-transition")
    root.style.removeProperty("--theme-radius")
  })
}
