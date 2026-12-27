// Shortcuts of a single key without a modifier, one set of rules for all of them.
// - Heard only while the enclosing tab is in front, and only for keys that belong to the box around the caller (`contexts/KeyScope`)
// - Never while the key is typed into a field, something else took it, or a dialog or picker is on display
"use client"

import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { useTabActive } from "@/contexts/TabContext"
import { isEditableTarget } from "@/lib/utils"
import { useEventListener } from "./useEventListener"

/** A dialog or picker on display; those of background tabs stay mounted below a `hidden` element. */
function isDialogOpen(): boolean {
  return Array.from(document.querySelectorAll('[aria-modal="true"], [data-floating-picker]')).some((dialog) => !dialog.closest("[hidden]"))
}

/** Run the entry of the lower-case key pressed. An undefined entry leaves its key alone: use it where there is nothing to act on. */
export function usePlainKeys(shortcuts: Record<string, (() => void) | undefined>): void {
  const isTabActive = useTabActive()
  const isOwnKeyTarget = useIsOwnKeyTarget()
  useEventListener("window", "keydown", (event) => {
    const run = shortcuts[event.key.toLowerCase()]
    if (!run || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey || event.repeat || event.isComposing || event.defaultPrevented) return
    if (!isOwnKeyTarget(event.target) || isEditableTarget(event.target, { includeSelect: true }) || isDialogOpen()) return
    event.preventDefault()
    run()
  }, { active: isTabActive })
}
