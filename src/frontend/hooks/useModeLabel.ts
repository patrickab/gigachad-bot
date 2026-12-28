// Reports a view's mode label to its host.
"use client"

import { useEffect, useEffectEvent } from "react"

export function useModeLabel(label: string, enabled: boolean, onModeLabel?: (label: string) => void): void {
  const announce = useEffectEvent(() => { if (enabled) onModeLabel?.(label) })
  useEffect(() => { announce() }, [label, enabled])
}
