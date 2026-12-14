// Opens an agent's floating window by its factory handle (`coder:<taskId>`, `orchestrator:<waveId>`, ...).
// - The provider is WorkspaceSurface; `null` means no window host above, so callers show no factory UI
// - Lives in features/pi because features/factory may import features/pi, not the reverse
"use client"

import { createContext, useContext } from "react"

export type OpenAgentWindow = (handle: string) => void

export const AgentWindowContext = createContext<OpenAgentWindow | null>(null)

export function useAgentWindow(): OpenAgentWindow | null {
  return useContext(AgentWindowContext)
}
