// What the brainstorm graph says by itself: the looks of a record no work node speaks for, and the entry of an agent's node.
import { TIERS } from "agent-factory/answers"
import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import type { AgentEntry } from "./brainstormOverview"
import type { StateLook } from "./planGraph/planGraphModel"

export type RecordStatus = "running" | "waiting" | "done" | "cancelled"

/** Of an idea, and of a goal without a wave. */
export const LOOK_BY_STATUS: Record<RecordStatus, StateLook> = {
  done: { label: "Finished", tone: "done" },
  waiting: { label: "Not started", tone: "waiting" },
  cancelled: { label: "Cancelled", tone: "quiet" },
  running: { label: "Running", tone: "running" },
}

/** None for a node without its agent's data. */
export function agentEntry(node: BrainstormGraphNode): AgentEntry[] {
  if (node.agent === undefined) return []
  const { handle, role, tier } = node.agent
  const knownTier = TIERS.find((known) => known === tier) ?? null
  return [{ handle, role, name: node.title, tier: knownTier, tokens: node.tokens, cost: node.cost }]
}
