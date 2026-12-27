// Opens an agent's page by its factory handle (`coder:<taskId>`, `orchestrator:<waveId>`, ...).
// - Provided by the app shell with `openAgent` (../snapAgentView); `null` means no place to open one (the phone), so callers show no factory UI
// - Here because the Pi tab and the factory overview both open agents, and the overview imports neither features/pi nor the rest of features/factory
"use client"

import { createContext, useContext } from "react"

/** Names the kind of an agent's page, for who asks which agent is on screen. */
export const AGENT_VIEW = { kind: "factory-agent" }

export type OpenAgentWindow = (handle: string) => void

export const AgentWindowContext = createContext<OpenAgentWindow | null>(null)

export function useAgentWindow(): OpenAgentWindow | null {
  return useContext(AgentWindowContext)
}
