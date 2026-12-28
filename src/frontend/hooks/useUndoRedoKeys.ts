// Undo and redo shortcuts of a view, heard anywhere in its key scope except in text fields.
"use client"

import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { useEventListener } from "@/hooks/useEventListener"
import { isEditableTarget, isModKey } from "@/lib/utils"

/**
 * Ctrl/Cmd+Z undoes, Ctrl/Cmd+Shift+Z and Ctrl/Cmd+Y redo.
 * Every enabled view of a key scope hears each press: with several at once `isOwnTarget` must accept it in only one.
 */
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
    const key = event.key.toLowerCase()
    // Undo first: on QWERTZ the physical KeyY, which redoes on other layouts, is labelled Z
    if (key === "z" && !event.shiftKey) {
      event.preventDefault()
      undo()
    } else if (key === "y" || event.code === "KeyY" || (key === "z" && event.shiftKey)) {
      event.preventDefault()
      redo()
    }
  }, { active: enabled })
}
