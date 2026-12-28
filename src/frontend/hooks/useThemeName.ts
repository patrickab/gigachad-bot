// Follows whether the app shows its light or its dark theme.
"use client"

import { useSyncExternalStore } from "react"
import { activeThemeName, type ThemeName } from "@/lib/palette"

export function subscribeRootClass(onChange: () => void): () => void {
  const observer = new MutationObserver(onChange)
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] })
  return () => observer.disconnect()
}

export function useThemeName(): ThemeName {
  return useSyncExternalStore(subscribeRootClass, activeThemeName, () => "dark")
}
