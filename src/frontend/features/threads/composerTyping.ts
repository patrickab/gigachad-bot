// Whether the user is writing a message right now: he typed a moment ago and the message is not sent yet.

/** A pause this long ends the typing. */
const TYPING_PAUSE_MS = 15_000

export function watchComposerTyping(): { isTyping: () => boolean; stop: () => void } {
  let editor: HTMLElement | null = null
  let typedAtMs = -Infinity

  const noteInput = ({ target }: Event) => {
    if (!(target instanceof HTMLElement) || !target.closest("[data-composer]")) return
    editor = target
    typedAtMs = Date.now()
  }
  // The editor empties when the message is sent; its placeholder is text inside it
  const isEmpty = (element: HTMLElement) => !element.textContent?.trim() || element.querySelector(".cm-placeholder") !== null
  const isTyping = () =>
    document.visibilityState === "visible" && Date.now() - typedAtMs < TYPING_PAUSE_MS && editor !== null && editor.isConnected && !isEmpty(editor)

  document.addEventListener("input", noteInput, true)
  return { isTyping, stop: () => document.removeEventListener("input", noteInput, true) }
}
