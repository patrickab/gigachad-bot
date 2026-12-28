// The user's key presses, clicks and touches: when the last one happened and which one is being handled now.
const PRESS_EVENTS = ["keydown", "pointerdown", "click"] as const
/** How long after a press what the page does counts as caused by the user. */
const USER_CAUSE_MS = 1_000

let lastPressAt = -Infinity
let handledPress: Event | null = null

export function listenForPresses(): void {
  // Capturing: a press is noted before any view handles it
  for (const type of PRESS_EVENTS) window.addEventListener(type, notePress, { capture: true, passive: true })
}

function notePress(event: Event): void {
  if (!event.isTrusted) return
  // The event's own time counts the wait for a busy main thread too
  lastPressAt = event.timeStamp
  handledPress = event
  // The browser sends all events of one press (keydown, input, ...) in one task: the next task handles something else
  setTimeout(() => {
    if (handledPress === event) handledPress = null
  })
}

/** When the press being handled happened, undefined outside the handling of one. */
export function handledPressAt(): number | undefined {
  return handledPress?.timeStamp
}

export function isPressRecent(): boolean {
  return performance.now() - lastPressAt <= USER_CAUSE_MS
}
