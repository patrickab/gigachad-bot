// Shortcuts of a single key without a modifier. They are heard only while the tab is in front and for the caller's own
// keys, and never while the key is typed into a field, was taken, or a dialog or picker is open.
"use client"

import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { useReadTabActive } from "@/contexts/TabContext"
import { isEditableTarget } from "@/lib/utils"
import { useEventListener } from "./useEventListener"

// Dialogs and pickers of background tabs stay mounted below a `hidden` element.
function isDialogOpen(): boolean {
  return Array.from(document.querySelectorAll('[aria-modal="true"], [data-floating-picker]')).some((dialog) => !dialog.closest("[hidden]"))
}

/** Run the entry of the lower-case key pressed. An undefined entry leaves its key alone: use it where there is nothing to act on. */
export function usePlainKeys(shortcuts: Record<string, (() => void) | undefined>): void {
  const readIsTabActive = useReadTabActive()
  const isOwnKeyTarget = useIsOwnKeyTarget()
  useEventListener("window", "keydown", (event) => {
    const run = shortcuts[event.key.toLowerCase()]
    if (!run || !readIsTabActive() || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey || event.repeat || event.isComposing || event.defaultPrevented) return
    if (!isOwnKeyTarget(event.target) || isEditableTarget(event.target, { includeSelect: true }) || isDialogOpen()) return
    event.preventDefault()
    run()
  })
}
