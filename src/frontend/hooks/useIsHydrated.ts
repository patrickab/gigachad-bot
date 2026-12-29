// Whether the page has taken over its prerendered HTML: only then may a component render a portal.
"use client"

import { useSyncExternalStore } from "react"

const subscribeNothing = () => () => {}

/** False while hydrating: a portal rendered then makes React discard the prerendered page and draw it anew. */
export function useIsHydrated(): boolean {
  return useSyncExternalStore(subscribeNothing, () => true, () => false)
}
