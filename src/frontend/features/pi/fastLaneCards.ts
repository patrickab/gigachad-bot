// The Plans tab's cards of fast-lane tasks: tasks started outside a plan's wave (`tasks.start`), from the parsed `tasks.list`.
// Pure, no React. Placement by state (contract fast-lane-cards):
// - running, reviewing, merging, waiting_answer, blocked, cancelled, interrupted and not yet started: Building, the state shown
// - done and merged: Landed
// - Active states always show; the finished ones (landed, cancelled, done without a merge) only for `RECENT_DAYS` days after their last change
// - A task already shown as a task line of an idea or plan card gets no card of its own
// - Newest change first
// Each card also carries its task as a one-agent plan tree, so it renders like a plan card (PlanTree.tsx).
import type { FactoryListedTask } from "@/lib/domain/factory"
import type { AgentEntry, OverviewCard, OverviewDot } from "./brainstormOverview"
import { tierOf, type PlanTree, type TreeStatus } from "./planTree"

const RECENT_DAYS = 7
const MS_PER_DAY = 24 * 60 * 60 * 1000
const FINISHED_STATES: ReadonlySet<string | null> = new Set(["done", "cancelled"])

export interface FastLaneCard {
  id: string
  title: string
  dot: OverviewDot
  /** The task's state as shown: "interrupted" when no runner lives, "starting" before its first state. */
  stateLabel: string
  /** The coder's open question while the task waits for an answer. */
  question: string | null
  cost: number | null
  /** The task's coder, whose handle opens its agent window. */
  agent: AgentEntry
  changedAt: string
  /** The task as a plan tree without branches: its coder is the tree's one agent. */
  tree: PlanTree
  /** When its merge landed on the target; null while not landed. */
  landedMs: number | null
}

export interface FastLaneSections {
  building: FastLaneCard[]
  landed: FastLaneCard[]
}


const DOT_BY_STATE: Record<string, OverviewDot> = {
  done: "done", blocked: "blocked", cancelled: "notYet", waiting_answer: "needsYou",
}

function dotOf(task: FactoryListedTask): OverviewDot {
  if (task.interrupted) return "blocked"
  return DOT_BY_STATE[task.state ?? ""] ?? "working"
}

function stateLabelOf(task: FactoryListedTask): string {
  if (task.interrupted) return "interrupted"
  return task.state === null ? "starting" : task.state.replace("_", " ")
}

const TREE_STATUS: Record<OverviewDot, TreeStatus> = {
  done: "done", blocked: "blocked", notYet: "cancelled", needsYou: "waiting", working: "running",
}

function treeOf(task: FactoryListedTask, agent: AgentEntry, dot: OverviewDot): PlanTree {
  const status = TREE_STATUS[dot] ?? "running"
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

function cardOf(task: FactoryListedTask): FastLaneCard {
  const launch = task.agents?.coder ?? null
  const { usage } = task
  const dot = dotOf(task)
  const agent: AgentEntry = {
    handle: task.contextHandles.coder,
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
    question: task.state === "waiting_answer" ? task.question : null,
    cost: usage?.cost ?? null,
    agent,
    changedAt,
    tree: treeOf(task, agent, dot),
    landedMs: isLanded(task) ? Date.parse(changedAt) : null,
  }
}

const isLanded = (task: FactoryListedTask) => task.state === "done" && task.merged !== null

/** Finished without being running anymore: only its last days are of interest. */
const isFinished = (task: FactoryListedTask) => FINISHED_STATES.has(task.state) && !task.interrupted

/** The ids of the tasks the cards show as task lines: an idea's fast-lane tasks and a plan's wave tasks. */
export function shownTaskIds(cards: readonly OverviewCard[]): Set<string> {
  const taskLines = cards.flatMap((card) => card.kind === "idea"
    ? card.tasks
    : card.specifications.flatMap((line) => line.waves.flatMap((wave) => wave.tasks)))
  return new Set(taskLines.map((line) => line.id))
}

/** The fast-lane tasks of `tasks` not in `shownIds` as cards of the Building and Landed sections, newest change first. */
export function fastLaneSections(tasks: readonly FactoryListedTask[], nowMs: number, shownIds: ReadonlySet<string>): FastLaneSections {
  const oldestShownMs = nowMs - RECENT_DAYS * MS_PER_DAY
  const isShown = (task: FactoryListedTask) => !isFinished(task) || Date.parse(task.at ?? task.createdAt) >= oldestShownMs
  const cards = tasks.filter((task) => task.wave === null && !shownIds.has(task.id)).filter(isShown)
  const newestFirst = (left: FastLaneCard, right: FastLaneCard) => right.changedAt.localeCompare(left.changedAt)
  const cardsOf = (isInSection: (task: FactoryListedTask) => boolean) => cards.filter(isInSection).map(cardOf).sort(newestFirst)
  return { building: cardsOf((task) => !isLanded(task)), landed: cardsOf(isLanded) }
}
