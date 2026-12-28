// Opens an agent's page from anywhere below the app shell.
"use client"

import { createContext, useContext } from "react"

/** The kind under which an agent's page is known to the snap views. */
export const AGENT_VIEW = { kind: "factory-agent" }

/** Takes the factory's handle of the agent: `coder:<taskId>`, `orchestrator:<waveId>`, ... */
export type OpenAgentWindow = (handle: string) => void

export const AgentWindowContext = createContext<OpenAgentWindow | null>(null)

/** Null where there is no place to open an agent's page, as on the phone. */
export function useAgentWindow(): OpenAgentWindow | null {
  return useContext(AgentWindowContext)
}
