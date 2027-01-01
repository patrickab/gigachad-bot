// Quiets the app while the user types a message: `data-typing` on the page's root, which app/globals.css turns into a fade of
// everything but the conversation and the composer. Listens on the document, so typing renders nothing.

/** Typing this long quiets the app. */
const QUIET_AFTER_MS = 3_000
/** A longer pause starts the count anew. Once quiet, a pause changes nothing. */
const LONGEST_PAUSE_MS = 2_000

const isTypedMessage = (event: Event) => event.target instanceof Element && event.target.closest("[data-composer]") !== null

/** Chrome also reports a resting pointer when the page changes under it. */
const isPointerMoved = (event: PointerEvent) => event.movementX !== 0 || event.movementY !== 0

/** Starts to watch the page for typing and returns what ends it. */
export function installTypingFocus(): () => void {
  const root = document.documentElement
  let typingSince: number | null = null
  let lastTyped = 0

  const end = () => {
    typingSince = null
    root.removeAttribute("data-typing")
  }
  const onInput = (event: Event) => {
    if (!isTypedMessage(event)) return end()
    const now = performance.now()
    if (typingSince === null || now - lastTyped > LONGEST_PAUSE_MS) typingSince = now
    lastTyped = now
    if (now - typingSince >= QUIET_AFTER_MS) root.setAttribute("data-typing", "")
  }
  const onPointerMove = (event: PointerEvent) => { if (isPointerMoved(event)) end() }
  const onKeyDown = (event: KeyboardEvent) => { if (event.key === "Escape") end() }

  const listening = new AbortController()
  // Captured: what handles Escape or a press often stops it
  const options = { capture: true, passive: true, signal: listening.signal }
  document.addEventListener("input", onInput, options)
  document.addEventListener("pointermove", onPointerMove, options)
  document.addEventListener("pointerdown", end, options)
  document.addEventListener("keydown", onKeyDown, options)
  document.addEventListener("focusin", end, options)
  document.addEventListener("focusout", end, options)
  return () => {
    listening.abort()
    end()
  }
}
