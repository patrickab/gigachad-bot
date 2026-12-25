// One-line agent row: role, name, then tier, tokens in/out and cost; the whole row opens the agent window.
// - Values are shown as the factory gives them; an unknown (null) cost shows the unknown mark, never 0; an unknown tier or tokens is left out
// - Formatting is shared with the agents table (./figures)
"use client"

import type { ReactNode } from "react"
import type { AgentType, Tier } from "agent-factory/answers"
import { formatCost, formatTokens } from "@/lib/domain/factory"

interface AgentLineProps {
  role: AgentType
  name: string
  tier: Tier | null
  tokens: { input: number; output: number } | null
  cost: number | null
  onOpen: () => void
}

export function AgentLine({ role, name, tier, tokens, cost, onOpen }: AgentLineProps): ReactNode {
  return (
    <button type="button" onClick={onOpen} className="flex w-full items-baseline gap-2 rounded px-1.5 py-0.5 text-left font-mono text-xs hover:bg-hover">
      <span className="shrink-0 text-ink-faint">{role}</span>
      <span className="min-w-0 flex-1 truncate text-ink">{name}</span>
      <span className="flex shrink-0 gap-2 tabular-nums text-ink-muted">
        {tier !== null && <span>{tier}</span>}
        {tokens !== null && <span>{formatTokens(tokens.input)} in · {formatTokens(tokens.output)} out</span>}
        <span>{formatCost(cost)}</span>
      </span>
    </button>
  )
}
