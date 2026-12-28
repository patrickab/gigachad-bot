// Copies text to the clipboard on any page, the one implementation of the package and the app.
// - `navigator.clipboard` exists only on https or localhost: over plain http, or when it refuses, a hidden textarea copies

/** Put `text` on the clipboard. Rejects when it could not be copied. */
export async function copyText(text: string): Promise<void> {
  if (!navigator.clipboard) return copyViaTextarea(text)
  try {
    await navigator.clipboard.writeText(text)
  } catch {
    copyViaTextarea(text)
  }
}

function copyViaTextarea(text: string) {
  const focused = document.activeElement as HTMLElement | null
  const area = document.createElement("textarea")
  area.value = text
  area.style.position = "fixed"
  area.style.opacity = "0"
  document.body.appendChild(area)
  try {
    area.select()
    if (!document.execCommand("copy")) throw new Error("The browser refused to copy")
  } finally {
    area.remove()
    focused?.focus()
  }
}
