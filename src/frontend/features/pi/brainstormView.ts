// Pure views of a brainstorm graph node for the Brainstorm tab: its status dot and the agents whose context it opens.
// Consumes the graph of lib/domain/brainstorm.ts (contract brainstorm-graph).
import type { StatusTone } from "@/components/ui/StatusDot"
import { planStore, type BrainstormGraph, type BrainstormRef, type GraphNode } from "@/lib/domain/brainstorm"
import { waveStageLabel, type FactoryWaveStage } from "@/lib/domain/factory"

export interface NodeStatus { tone: StatusTone; hollow: boolean; label: string }

const QUESTION_STATUS: Record<string, NodeStatus> = {
  open: { tone: "attention", hollow: false, label: "open" },
  answered: { tone: "done", hollow: false, label: "answered" },
}

const WORK_STATUS: Record<string, NodeStatus> = {
  brainstorm: { tone: "idle", hollow: true, label: "brainstorm" },
  planned: { tone: "idle", hollow: false, label: "planned" },
  factory: { tone: "active", hollow: false, label: "running" },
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

function knownStatus(node: GraphNode): NodeStatus | undefined {
  switch (node.kind) {
    case "question": return QUESTION_STATUS[node.state]
    case "wave": return waveStatus(node.state)
    case "task": return taskStatus(node.state)
    default: return WORK_STATUS[node.state]
  }
}

export function nodeStatus(node: GraphNode): NodeStatus {
  return knownStatus(node) ?? { tone: "idle", hollow: false, label: node.state }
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
