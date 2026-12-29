// Tells a menu or panel that the user pressed somewhere outside it.
"use client"

import type { RefObject } from "react"
import { useEventListener } from "@/hooks/useEventListener"

/** Call `onOutside` on a press outside `ref` while `active`. */
export function useOutsidePress(
  ref: RefObject<HTMLElement | null>,
  onOutside: () => void,
  { active = true }: { active?: boolean } = {},
) {
  useEventListener("document", "mousedown", (e) => {
    if (ref.current && !ref.current.contains(e.target as Node)) onOutside()
  }, { active })
}
