// Undo and redo shortcuts on the window, never those pressed in a text field.
// - Every enabled user hears every press of its own `KeyScope`: several at once need `isOwnTarget` so that only one of them acts
"use client"

import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { useEventListener } from "@/hooks/useEventListener"
import { isEditableTarget, isModKey } from "@/lib/utils"

/** Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z and Ctrl/Cmd+Y redo, while `enabled` and only for presses whose target `isOwnTarget` accepts. */
export function useUndoRedoKeys(
  undo: () => void,
  redo: () => void,
  enabled: boolean,
  isOwnTarget: (target: EventTarget | null) => boolean = () => true,
) {
  const isInScope = useIsOwnKeyTarget()
  useEventListener("window", "keydown", (event) => {
    if (!isModKey(event) || isEditableTarget(event.target) || !isOwnTarget(event.target)) return
    if (!isInScope(event.target)) return
    const key = event.key.toLowerCase() // Shift uppercases it, so Ctrl+Shift+Z arrives as "Z"
    // Redo also matches `code` — the physical key — for layouts where `key` isn't "y".
    // The undo branch must stay first: on QWERTZ the KeyY position is labelled Z.
    if (key === "z" && !event.shiftKey) {
      event.preventDefault()
      undo()
    } else if (key === "y" || event.code === "KeyY" || (key === "z" && event.shiftKey)) {
      event.preventDefault()
      redo()
    }
  }, { active: enabled })
}
