// Pure views of a brainstorm graph node for the Brainstorm tab: its status dot, spend, whether its card starts open, an agent's
// launch and the agents whose context it opens. Consumes the graph of lib/domain/brainstorm.ts (contract brainstorm-graph).
import type { StatusTone } from "@/components/ui/StatusDot"
import {
  isNodeFinished, recordItem,
  type Brainstorm, type BrainstormPoint, type BrainstormItem, type BrainstormGraph, type GraphAgent, type GraphCard,
  type GraphNode, type GraphNodeKind, type GraphStatus,
} from "@/lib/domain/brainstorm"
import { waveStageLabel, type FactoryWaveStage } from "@/lib/domain/factory"
import { formatCost, formatTokens } from "./subagents"

export interface NodeStatus { tone: StatusTone; hollow: boolean; label: string }

const RECORD_STATUS: Record<GraphStatus, NodeStatus> = {
  open: { tone: "idle", hollow: true, label: "open" },
  answered: { tone: "done", hollow: false, label: "answered" },
  decided: { tone: "done", hollow: false, label: "decided" },
  planned: { tone: "idle", hollow: false, label: "planned" },
  building: { tone: "active", hollow: false, label: "in factory" },
  landed: { tone: "done", hollow: false, label: "landed" },
  parked: { tone: "idle", hollow: true, label: "parked" },
}

const READY_STATUS: NodeStatus = { tone: "done", hollow: false, label: "ready" }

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

/** A record's status; a decided idea or specification is ready for a plan. */
function recordStatus(node: GraphNode): NodeStatus {
  const isReady = node.status === "decided" && (node.kind === "idea" || node.kind === "specification")
  return isReady ? READY_STATUS : RECORD_STATUS[node.status] ?? { tone: "idle", hollow: false, label: node.status }
}

/** The status dot and word of a node: a record's (state null) from its `status`, a wave's, task's or agent's from its `state`. */
export function nodeStatus(node: GraphNode): NodeStatus {
  const { state } = node
  if (state === null) return recordStatus(node)
  if (node.kind === "wave") return waveStatus(state) ?? { tone: "idle", hollow: false, label: state }
  return taskStatus(state)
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
export function nodeAgents(node: GraphNode, graph: BrainstormGraph): NodeAgent[] {
  if (node.kind === "wave") {
    return [{ label: "Orchestrator", handle: `orchestrator:${node.id}` }, { label: "Reviewer", handle: `reviewer:${node.id}` }]
  }
  if (node.kind === "task" && node.state !== "pending") {
    const waveIds = new Set(graph.nodes.filter((candidate) => candidate.kind === "wave").map((wave) => wave.id))
    const isInWave = node.from.some((id) => waveIds.has(id))
    const coder = { label: "Coder", handle: `coder:${node.id}` }
    return isInWave ? [coder] : [coder, { label: "Reviewer", handle: `reviewer:${node.id}` }]
  }
  return []
}

/** `summary`: a line under the title, e.g. a specification's first requirement. */
export interface CardFacts { counts: string; summary: string }

const count = (total: number, noun: string) => `${total} ${noun}${total === 1 ? "" : "s"}`
const countDone = (cards: readonly GraphCard[]) => cards.filter((card) => card.node.state === "done" || card.node.state === "merged").length

/** Whether a task has no wave above it: a fast-lane task. */
export function isFastLaneTask(node: GraphNode, graph: BrainstormGraph): boolean {
  const waveIds = new Set(graph.nodes.filter((candidate) => candidate.kind === "wave").map((wave) => wave.id))
  return node.kind === "task" && !node.from.some((id) => waveIds.has(id))
}

/** A question absorbs the decisions that close it (its decision children): they leave its children and their own children move up beside the question's. */
export function answerView(card: GraphCard): { decisions: GraphNode[]; children: GraphCard[] } {
  if (card.node.kind !== "question") return { decisions: [], children: card.children }
  const isCloser = (child: GraphCard) => child.node.kind === "decision"
  const closers = card.children.filter(isCloser)
  return {
    decisions: closers.map((closer) => closer.node),
    children: [...card.children.filter((child) => !isCloser(child)), ...closers.flatMap((closer) => closer.children)],
  }
}

const isOpenPoint = (node: GraphNode, brainstorm: Brainstorm) =>
  node.kind === "point" && (recordItem(brainstorm, node) as BrainstormPoint | null)?.state === "open"

/** Who writes as the owner: the owner through the views and the supervisor; every other author is a factory role. */
const OWNER_AUTHORS: ReadonlySet<string> = new Set(["user", "supervisor"])

const isDecisionOnOwnersBehalf = (node: GraphNode, brainstorm: Brainstorm) => {
  const author = node.kind === "decision" ? recordItem(brainstorm, node)?.by : undefined
  return author !== undefined && !OWNER_AUTHORS.has(author)
}

/** The order of a plan's notes; a child of another kind is no note. */
const PLAN_NOTE_ORDER: readonly GraphNodeKind[] = ["point", "decision", "feedback"]

function planNoteRank(child: GraphCard, brainstorm: Brainstorm): number {
  const { node } = child
  if (node.kind === "decision" && !isDecisionOnOwnersBehalf(node, brainstorm)) return -1
  return PLAN_NOTE_ORDER.indexOf(node.kind)
}

/**
 * A plan's children split into its notes and the child cards; other cards keep every child.
 *
 * - notes: its points, the decisions taken on the owner's behalf, its feedback, in that order
 * - children: the rest, decisions by the owner or the supervisor among them
 */
export function splitPlanNotes(
  node: GraphNode, children: readonly GraphCard[], brainstorm: Brainstorm,
): { notes: GraphNode[]; children: GraphCard[] } {
  if (node.kind !== "plan") return { notes: [], children: [...children] }
  const isNote = (child: GraphCard) => planNoteRank(child, brainstorm) >= 0
  const notes = children.filter(isNote).sort((first, second) => planNoteRank(first, brainstorm) - planNoteRank(second, brainstorm))
  return { notes: notes.map((note) => note.node), children: children.filter((child) => !isNote(child)) }
}

/** The quiet line of a plan's notes, `3 points (1 open) · 5 decisions · 2 feedback`; empty without notes. */
export function planNotesLine(notes: readonly GraphNode[], brainstorm: Brainstorm): string {
  const points = notes.filter((note) => note.kind === "point")
  const openPoints = points.filter((point) => isOpenPoint(point, brainstorm)).length
  const decisionCount = notes.filter((note) => note.kind === "decision").length
  const feedbackCount = notes.filter((note) => note.kind === "feedback").length
  const pointsPart = points.length > 0 && `${count(points.length, "point")}${openPoints > 0 ? ` (${openPoints} open)` : ""}`
  const decisionsPart = decisionCount > 0 && count(decisionCount, "decision")
  const feedbackPart = feedbackCount > 0 && `${feedbackCount} feedback`
  return [pointsPart, decisionsPart, feedbackPart].filter((part) => part !== false).join(" · ")
}

/** The summed cost of the plans and fast-lane tasks below a card, each counted once; a plan's cost already holds its waves and tasks. */
function factoryCost(card: GraphCard): number {
  const seen = new Set<string>()
  const sum = (cards: readonly GraphCard[]): number => cards.reduce((total, { node, children }) => {
    if (seen.has(node.id)) return total
    seen.add(node.id)
    return total + (node.kind === "plan" || node.kind === "task" ? node.cost : sum(children))
  }, 0)
  return sum(card.children)
}

/** What helps trace a card at a glance: the counts at its top right and a summary line. */
export function cardFacts(card: GraphCard, brainstorm: Brainstorm): CardFacts {
  const { node, children } = card
  const summary = ""
  const item = recordItem(brainstorm, node)
  switch (node.kind) {
    case "idea": {
      const questions = children.filter((child) => child.node.kind === "question")
      const answered = questions.filter((question) => question.node.status === "answered").length
      const cost = factoryCost(card)
      const parts = [questions.length > 0 && `${answered}/${questions.length} answered`, cost > 0 && formatCost(cost)]
      return { counts: parts.filter((part) => part !== false).join(" · "), summary }
    }
    case "specification": {
      const [firstRequirement = ""] = (item as BrainstormItem<"specification"> | null)?.requirements ?? []
      return { counts: "", summary: firstRequirement }
    }
    case "decision": {
      const questionIds = new Set(brainstorm.logs.question.items.map((question) => question.id))
      const closes = node.from.filter((id) => questionIds.has(id))
      return { counts: count(closes.length, "question"), summary }
    }
    case "plan": {
      const waves = children.filter((child) => child.node.kind === "wave")
      return { counts: `${countDone(waves)}/${waves.length} waves`, summary }
    }
    case "wave": {
      const tasks = children.filter((child) => child.node.kind === "task")
      return { counts: `${countDone(tasks)}/${tasks.length}`, summary }
    }
    default:
      return { counts: "", summary }
  }
}
