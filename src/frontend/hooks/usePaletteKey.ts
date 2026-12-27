"use client"

import { useSyncExternalStore } from "react"

function subscribePalette(onChange: () => void): () => void {
  const observer = new MutationObserver(onChange)
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-palette"] })
  return () => observer.disconnect()
}

/** Changes when a custom theme came to rest (`lib/theme/customTheme.ts`): for code that reads role colors itself and redraws expensively. */
export function usePaletteKey(): string {
  return useSyncExternalStore(subscribePalette, () => document.documentElement.dataset.palette ?? "", () => "")
}
