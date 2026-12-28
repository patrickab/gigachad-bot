// Copies text to the clipboard, also on pages served over plain http.

/** Rejects when the text could not be copied. */
export async function copyText(text: string): Promise<void> {
  // Browsers offer it only on https and localhost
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
