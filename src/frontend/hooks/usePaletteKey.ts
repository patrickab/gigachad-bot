// Lets code that draws with the app's colors itself follow a change of the custom theme.
"use client"

import { useSyncExternalStore } from "react"

function subscribePalette(onChange: () => void): () => void {
  const observer = new MutationObserver(onChange)
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-palette"] })
  return () => observer.disconnect()
}

/** A key that changes with the custom theme, once its colors rest rather than on every step of a slider. */
export function usePaletteKey(): string {
  return useSyncExternalStore(subscribePalette, () => document.documentElement.dataset.palette ?? "", () => "")
}
