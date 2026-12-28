// The factory overview's cards of fast-lane tasks, those started outside a plan's wave, in the Building and Landed sections.
import { compactStateLabel, type FactoryTask } from "@/lib/domain/factory"
import type { AgentEntry, OverviewCard, OverviewDot } from "./brainstormOverview"
import { tierOf, type PlanTree, type TreeStatus } from "./planTree"

const RECENT_DAYS = 7
const MS_PER_DAY = 24 * 60 * 60 * 1000
const FINISHED_STATES: ReadonlySet<string | null> = new Set(["done", "cancelled"])

export interface FastLaneCard {
  id: string
  title: string
  dot: OverviewDot
  stateLabel: string
  cost: number | null
  agent: AgentEntry
  changedAt: string
  tree: PlanTree
  landedMs: number | null
}

export interface FastLaneSections {
  building: FastLaneCard[]
  landed: FastLaneCard[]
}

const DOT_BY_STATE: Record<string, OverviewDot> = {
  done: "done", reviewing: "landing", merging: "landing", blocked: "blocked", cancelled: "notYet", waiting_answer: "needsYou",
}

function dotOf(task: FactoryTask): OverviewDot {
  if (task.interrupted) return "blocked"
  return DOT_BY_STATE[task.state ?? ""] ?? "working"
}

function stateLabelOf(task: FactoryTask): string {
  return compactStateLabel(task.interrupted ? "interrupted" : (task.state ?? "starting"))
}

const TREE_STATUS: Record<OverviewDot, TreeStatus> = {
  done: "done", blocked: "blocked", notYet: "cancelled", needsYou: "waiting", working: "running", landing: "landing",
}

function treeOf(task: FactoryTask, agent: AgentEntry, dot: OverviewDot): PlanTree {
  const status = TREE_STATUS[dot]
  const startedMs = Date.parse(task.createdAt)
  const endedMs = isFinished(task) && task.at !== null ? Date.parse(task.at) : null
  const span = Number.isNaN(startedMs) ? null : { startedMs, endedMs }
  const { usage } = task
  const tokens = usage === null ? null : { input: usage.input, output: usage.output, cacheRead: usage.cacheRead, cacheWrite: usage.cacheWrite }
  const cost = usage?.cost ?? null
  return {
    status,
    summary: { span, tasksDone: status === "done" ? 1 : 0, tasksTotal: 1, openPoints: 0, tokens, cost },
    agents: [{ handle: agent.handle, role: agent.role, tier: agent.tier, name: agent.name, status, span, tokens, cost }],
    branches: [],
    landing: null,
  }
}

function cardOf(task: FactoryTask): FastLaneCard {
  const launch = task.agents?.coder ?? null
  const { usage } = task
  const dot = dotOf(task)
  const agent: AgentEntry = {
    handle: `${task.role}:${task.id}`,
    role: task.role,
    name: launch?.model.slice(launch.model.lastIndexOf("/") + 1) ?? task.role,
    tier: tierOf(launch?.tier ?? null),
    tokens: usage === null ? null : { input: usage.input, output: usage.output },
    cost: usage?.cost ?? null,
  }
  const changedAt = task.at ?? task.createdAt
  return {
    id: task.id,
    title: task.title,
    dot,
    stateLabel: stateLabelOf(task),
    cost: usage?.cost ?? null,
    agent,
    changedAt,
    tree: treeOf(task, agent, dot),
    landedMs: isLanded(task) ? Date.parse(changedAt) : null,
  }
}

const isLanded = (task: FactoryTask) => task.state === "done" && task.merged !== null

const isFinished = (task: FactoryTask) => FINISHED_STATES.has(task.state) && !task.interrupted

export function shownTaskIds(cards: readonly OverviewCard[]): Set<string> {
  const taskLines = cards.flatMap((card) => card.kind === "idea"
    ? card.tasks
    : card.specifications.flatMap((line) => line.waves.flatMap((wave) => wave.tasks)))
  return new Set(taskLines.map((line) => line.id))
}

/** Newest change first, without the tasks of `shownIds`; finished ones only for `RECENT_DAYS` after their last change. */
export function fastLaneSections(tasks: readonly FactoryTask[], nowMs: number, shownIds: ReadonlySet<string>): FastLaneSections {
  const oldestShownMs = nowMs - RECENT_DAYS * MS_PER_DAY
  const isShown = (task: FactoryTask) => !isFinished(task) || Date.parse(task.at ?? task.createdAt) >= oldestShownMs
  const cards = tasks.filter((task) => task.wave === null && !shownIds.has(task.id)).filter(isShown)
  const newestFirst = (left: FastLaneCard, right: FastLaneCard) => right.changedAt.localeCompare(left.changedAt)
  const cardsOf = (isInSection: (task: FactoryTask) => boolean) => cards.filter(isInSection).map(cardOf).sort(newestFirst)
  return { building: cardsOf((task) => !isLanded(task)), landed: cardsOf(isLanded) }
}
