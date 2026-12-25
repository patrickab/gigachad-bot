// Copying text to the clipboard from any page, used by the terminals.
// - `navigator.clipboard` exists only on https or localhost: plain http over the tailnet copies through a hidden textarea

/** Put `text` on the clipboard. */
export function copyText(text: string) {
  if (window.isSecureContext && navigator.clipboard) {
    void navigator.clipboard.writeText(text).catch(() => copyViaTextarea(text))
    return
  }
  copyViaTextarea(text)
}

function copyViaTextarea(text: string) {
  const focused = document.activeElement as HTMLElement | null
  const area = document.createElement("textarea")
  area.value = text
  area.style.position = "fixed"
  area.style.opacity = "0"
  document.body.appendChild(area)
  area.select()
  document.execCommand("copy")
  area.remove()
  focused?.focus()
}
