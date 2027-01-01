// The factory overview's cards of fast-lane tasks, those started outside a plan's wave, beside its plans.
import { compactStateLabel, type FactoryTask } from "@/lib/domain/factory"
import type { OverviewCard } from "./brainstormOverview"
import type { StateLook } from "./planGraph/planGraphModel"
import { LOOK_BY_STATUS, workStatus, type WorkStatus } from "./planStatus"

const RECENT_DAYS = 7
const MS_PER_DAY = 24 * 60 * 60 * 1000
const FINISHED_STATES: ReadonlySet<string | null> = new Set(["done", "cancelled"])

export interface FastLaneCard {
  id: string
  title: string
  look: StateLook
  stateLabel: string
  /** Opens its agent's page. */
  agentHandle: string
  changedAt: string
  /** Null unless it landed. */
  landedMs: number | null
}

export interface FastLaneSections {
  building: FastLaneCard[]
  landed: FastLaneCard[]
  /** Cancelled, or finished without landing. */
  parked: FastLaneCard[]
}

const isWaitingForAnswer = (task: FactoryTask) => task.state === "waiting_answer" && !task.interrupted

function statusOf(task: FactoryTask): WorkStatus {
  if (task.interrupted) return "blocked"
  return isWaitingForAnswer(task) ? "waiting" : workStatus(task.state)
}

function stateLabelOf(task: FactoryTask): string {
  return compactStateLabel(task.interrupted ? "interrupted" : (task.state ?? "starting"))
}

function cardOf(task: FactoryTask): FastLaneCard {
  const changedAt = task.at ?? task.createdAt
  return {
    id: task.id,
    title: task.title,
    look: LOOK_BY_STATUS[statusOf(task)],
    stateLabel: stateLabelOf(task),
    agentHandle: `${task.role}:${task.id}`,
    changedAt,
    landedMs: isLanded(task) ? Date.parse(changedAt) : null,
  }
}

const isLanded = (task: FactoryTask) => task.state === "done" && task.merged !== null

const isFinished = (task: FactoryTask) => FINISHED_STATES.has(task.state) && !task.interrupted

export function shownTaskIds(cards: readonly OverviewCard[]): Set<string> {
  return new Set(cards.flatMap((card) => card.kind === "idea"
    ? card.tasks.map((task) => task.id)
    : card.specifications.flatMap((line) => line.waves.flatMap((wave) => wave.taskIds))))
}

/** Newest change first, without the tasks of `shownIds`; finished ones only for `RECENT_DAYS` after their last change. */
export function fastLaneSections(tasks: readonly FactoryTask[], nowMs: number, shownIds: ReadonlySet<string>): FastLaneSections {
  const oldestShownMs = nowMs - RECENT_DAYS * MS_PER_DAY
  const isShown = (task: FactoryTask) => !isFinished(task) || Date.parse(task.at ?? task.createdAt) >= oldestShownMs
  const cards = tasks.filter((task) => task.wave === null && !shownIds.has(task.id)).filter(isShown)
  const newestFirst = (left: FastLaneCard, right: FastLaneCard) => right.changedAt.localeCompare(left.changedAt)
  const cardsOf = (isInSection: (task: FactoryTask) => boolean) => cards.filter(isInSection).map(cardOf).sort(newestFirst)
  return {
    building: cardsOf((task) => !isFinished(task)),
    landed: cardsOf(isLanded),
    parked: cardsOf((task) => isFinished(task) && !isLanded(task)),
  }
}
