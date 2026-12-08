// Pure views of a brainstorm graph node for the Brainstorm tab: its status dot, spend, whether its card starts open, an agent's
// launch and the agents whose context it opens. Consumes the graph of lib/domain/brainstorm.ts (contract brainstorm-graph).
import type { StatusTone } from "@/components/ui/StatusDot"
import {
  isNodeFinished, planStore, recordItem,
  type Brainstorm, type BrainstormDecision, type BrainstormGraph, type BrainstormRef, type GraphAgent, type GraphCard,
  type GraphNode, type GraphNodeKind,
} from "@/lib/domain/brainstorm"
import { waveStageLabel, type FactoryWaveStage } from "@/lib/domain/factory"
import { formatCost, formatTokens } from "./subagents"

export interface NodeStatus { tone: StatusTone; hollow: boolean; label: string }

const QUESTION_STATUS: Record<string, NodeStatus> = {
  open: { tone: "idle", hollow: false, label: "open" },
  answered: { tone: "done", hollow: false, label: "answered" },
}

const WORK_STATUS: Record<string, NodeStatus> = {
  brainstorm: { tone: "idle", hollow: true, label: "brainstorm" },
  planned: { tone: "idle", hollow: false, label: "planned" },
  factory: { tone: "active", hollow: false, label: "in factory" },
  landed: { tone: "done", hollow: false, label: "landed" },
}

const WAVE_TONE: Record<FactoryWaveStage, StatusTone> = {
  merged: "done",
  cancelled: "idle",
  queued: "idle",
  waiting_approve: "attention",
  rejected: "attention",
  blocked: "error",
  orchestrating: "active",
  building: "active",
  reviewing: "active",
  merging: "active",
}

const TASK_TONE: Record<string, StatusTone> = {
  done: "done",
  pending: "idle",
  cancelled: "idle",
  waiting_answer: "attention",
  waiting_approve: "attention",
  blocked: "error",
  running: "active",
  reviewing: "active",
  merging: "active",
}

const isWaveStage = (state: string): state is FactoryWaveStage => state in WAVE_TONE

function waveStatus(state: string): NodeStatus | undefined {
  if (!isWaveStage(state)) return undefined
  return { tone: WAVE_TONE[state], hollow: false, label: waveStageLabel({ stage: state, reason: null, interrupted: false }) }
}

function taskStatus(state: string): NodeStatus {
  return { tone: TASK_TONE[state] ?? "idle", hollow: state === "pending", label: state.replaceAll("_", " ") }
}

const DECIDED_STATUS: NodeStatus = { tone: "done", hollow: false, label: "decided" }
const READY_STATUS: NodeStatus = { tone: "done", hollow: false, label: "ready" }

const isOpenQuestion = (card: GraphCard) => card.node.kind === "question" && card.node.state === "open"

/** Before any factory work: a decision is decided, an idea or specification is ready once no open question is left under it. */
function brainstormStatus(node: GraphNode, children: readonly GraphCard[]): NodeStatus {
  if (node.kind === "decision") return DECIDED_STATUS
  const isAskable = node.kind === "idea" || node.kind === "specification"
  if (isAskable && !children.some(isOpenQuestion)) return READY_STATUS
  return WORK_STATUS.brainstorm
}

function knownStatus(node: GraphNode, children: readonly GraphCard[]): NodeStatus | undefined {
  switch (node.kind) {
    case "question": return QUESTION_STATUS[node.state]
    case "wave": return waveStatus(node.state)
    case "task":
    case "agent": return taskStatus(node.state)
    default: return node.state === "brainstorm" ? brainstormStatus(node, children) : WORK_STATUS[node.state]
  }
}

/** The status dot and word of a node; `children` are the cards nested under it, which tell whether an idea has open questions. */
export function nodeStatus(node: GraphNode, children: readonly GraphCard[] = []): NodeStatus {
  return knownStatus(node, children) ?? { tone: "idle", hollow: false, label: node.state }
}

/** Kinds whose cards start closed: below the plan level, so the tab stays readable. */
const COLLAPSED_KINDS: ReadonlySet<GraphNodeKind> = new Set(["wave", "task", "agent"])

/** Whether a card starts open: at or above the plan level, and neither finished, landed nor parked. */
export function isOpenByDefault(node: GraphNode): boolean {
  if (COLLAPSED_KINDS.has(node.kind)) return false
  const isSetAside = node.status === "landed" || node.status === "parked"
  return !isNodeFinished(node) && !isSetAside
}

/** Tokens and cost at a card's bottom right, `↑12k ↓3.1k · $0.42`; null when nothing is spent. */
export function formatSpend(node: GraphNode): string | null {
  const { input, output } = node.tokens
  const hasTokens = input + output > 0
  if (!hasTokens && node.cost === 0) return null
  const cost = formatCost(node.cost)
  return hasTokens ? `↑${formatTokens(input)} ↓${formatTokens(output)} · ${cost}` : cost
}

/** An agent's recorded launch, `small · claude-sonnet-4 · high` with the model's provider dropped; null while none is recorded. */
export function agentLaunch(agent: GraphAgent): string | null {
  const model = agent.model?.split("/").pop() ?? null
  const parts = [agent.tier, model, agent.thinking].filter((part) => part !== null)
  return parts.length > 0 ? parts.join(" · ") : null
}

/** An agent's first-request cache share, `85% cache`; empty without one. */
export function formatCacheShare(agent: GraphAgent): string {
  return agent.cacheShare === null ? "" : `${Math.round(agent.cacheShare * 100)}% cache`
}

export interface NodeAgent { label: string; handle: string }

/** The agents of `node` with a recorded context; `coder:` serves every task role (the core reads the task's own session). */
export function nodeAgents(node: GraphNode, graph: BrainstormGraph, ref: BrainstormRef): NodeAgent[] {
  if (node.kind === "wave") {
    return [{ label: "Orchestrator", handle: `orchestrator:${node.id}` }, { label: "Reviewer", handle: `reviewer:${node.id}` }]
  }
  if (node.kind === "task" && node.state !== "pending") {
    const waveIds = new Set(graph.nodes.filter((candidate) => candidate.kind === "wave").map((wave) => wave.id))
    const isInWave = node.from.some((id) => waveIds.has(id))
    const coder = { label: "Coder", handle: `coder:${node.id}` }
    return isInWave ? [coder] : [coder, { label: "Reviewer", handle: `reviewer:${node.id}` }]
  }
  if (node.kind === "plan" && node.state !== "brainstorm") {
    return [{ label: "Planner", handle: `planner:${planStore(ref, node.title)}` }]
  }
  return []
}

/** A line of a card that names another card its nesting does not show: `label` its relation, `id` the card it leads to. */
export interface CardReference { label: string; id: string; title: string }

export interface CardFacts { counts: string; references: CardReference[] }

const count = (total: number, noun: string) => `${total} ${noun}${total === 1 ? "" : "s"}`
const countDone = (cards: readonly GraphCard[]) => cards.filter((card) => card.node.state === "done" || card.node.state === "merged").length

/** Whether a task has no wave above it: a fast-lane task. */
export function isFastLaneTask(node: GraphNode, graph: BrainstormGraph): boolean {
  const waveIds = new Set(graph.nodes.filter((candidate) => candidate.kind === "wave").map((wave) => wave.id))
  return node.kind === "task" && !node.from.some((id) => waveIds.has(id))
}

/** What helps trace a card at a glance: the counts at its top right and the other parents of a node nested under several. */
export function cardFacts(card: GraphCard, brainstorm: Brainstorm): CardFacts {
  const { node, children } = card
  const titleOf = (id: string) => brainstorm.graph.nodes.find((candidate) => candidate.id === id)?.title
  const references = (label: string, ids: readonly string[]): CardReference[] =>
    ids.flatMap((id) => { const title = titleOf(id); return title === undefined ? [] : [{ label, id, title }] })
  const parentId = card.key.split("/").at(-2)
  const otherParents = node.from.length > 1 ? node.from.filter((id) => id !== parentId) : []
  const alsoUnder = references("also under", otherParents)
  const item = recordItem(brainstorm, node)
  switch (node.kind) {
    case "idea": {
      const open = children.filter((child) => child.node.kind === "question" && child.node.state === "open").length
      return { counts: count(open, "open question"), references: alsoUnder }
    }
    case "decision": {
      const closes = (item as BrainstormDecision | null)?.closes_questions ?? []
      return { counts: count(closes.length, "question"), references: alsoUnder }
    }
    case "plan": {
      const waves = children.filter((child) => child.node.kind === "wave")
      return { counts: `${countDone(waves)}/${waves.length} waves`, references: alsoUnder }
    }
    case "wave": {
      const tasks = children.filter((child) => child.node.kind === "task")
      return { counts: `${countDone(tasks)}/${tasks.length}`, references: alsoUnder }
    }
    default:
      return { counts: "", references: alsoUnder }
  }
}
