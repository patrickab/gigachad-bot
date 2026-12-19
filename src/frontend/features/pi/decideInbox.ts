// The Factory sidebar's Decide inbox model: every item that waits on the owner, each once. Pure, no React; DecideInbox.tsx draws it.
// Consumes the brainstorm overview's cards (./brainstormOverview), the repo's parsed `tasks.list` and the session's waves.
// - Brainstorm questions: the open questions of the cards waiting on the owner (dot `needsYou`); a question several cards hold
//   (an idea and its plan) is one item naming every holder
// - Coder questions: tasks in `waiting_answer`, outside a wave or in an open wave of the session (waves of other sessions are not ours)
// - Blocked tasks: fast-lane tasks blocked or interrupted; a wave's own blocked tasks are its orchestrator's to rule on
// - Plan approvals: plans with specifications, neither approved nor started nor cancelled
// - Order: most blocking kind first (`KIND_ORDER`), then oldest first, so what waited longest is on top
// - Orchestrator questions are missing: `waves.list` does not carry a wave's open orchestrator question
import type { FactoryListedTask, FactoryWave } from "@/lib/domain/factory"
import type { OverviewCard, PlanCard, QuestionLine } from "./brainstormOverview"

export type DecisionKind = "coderQuestion" | "blockedTask" | "brainstormQuestion" | "planApproval"

/** Kinds by how much they block, first the most: a live coder waits, a task stopped, planning waits, a start waits. */
const KIND_ORDER: readonly DecisionKind[] = ["coderQuestion", "blockedTask", "brainstormQuestion", "planApproval"]

interface DecisionBase {
  /** Unique over all kinds: `<kind prefix>:<record or task id>`. */
  id: string
  /** One line: the question's title, the ask's first line, the task's or plan's title. */
  title: string
  /** What it belongs to: idea or plan names, a wave tag, "fast lane". */
  context: string
  /** ISO time since it waits. */
  at: string
  /** Markdown shown when expanded; "" for none. */
  text: string
}
export type DecisionItem = DecisionBase & (
  | { kind: "brainstormQuestion"; line: QuestionLine }
  | { kind: "coderQuestion" | "blockedTask"; taskId: string }
  | { kind: "planApproval"; planId: string }
)

/** The session's waves as the inbox reads them. */
export type SessionWave = Pick<FactoryWave, "id" | "tag" | "stage">

const FINAL_WAVE_STAGES: ReadonlySet<string> = new Set(["merged", "cancelled"])
const FAST_LANE = "fast lane"

export const questionDecisionId = (questionId: string) => `question:${questionId}`
export const taskDecisionId = (taskId: string) => `task:${taskId}`
const planDecisionId = (planId: string) => `plan:${planId}`

/** The first non-blank line of `text` without its markdown heading or list marker. */
export function firstLine(text: string): string {
  const line = text.split("\n").find((candidate) => candidate.trim() !== "") ?? ""
  return line.replace(/^\s*(?:#+|[-*>])\s*/, "").trim()
}

/** Every open question of the cards waiting on the owner once, with the titles of the cards holding it, ideas first. */
function brainstormQuestions(cards: readonly OverviewCard[]): DecisionItem[] {
  const waitingCards = cards.filter((card) => card.dot === "needsYou").toSorted((first, second) =>
    Number(first.kind === "plan") - Number(second.kind === "plan"))
  const holdersById = new Map<string, { line: QuestionLine; holders: string[] }>()
  for (const card of waitingCards) {
    for (const line of card.openQuestions) {
      const entry = holdersById.get(line.question.id) ?? { line, holders: [] }
      if (!entry.holders.includes(card.title)) entry.holders.push(card.title)
      holdersById.set(line.question.id, entry)
    }
  }
  return [...holdersById.values()].map(({ line, holders }) => ({
    kind: "brainstormQuestion", id: questionDecisionId(line.question.id), line,
    title: line.question.title ?? "", context: holders.join(", "), at: line.question.at, text: line.question.text ?? "",
  }))
}

const isAsking = (task: FactoryListedTask) => task.state === "waiting_answer" && !task.interrupted
const isBlocked = (task: FactoryListedTask) => task.state === "blocked" || task.interrupted

function taskItems(tasks: readonly FactoryListedTask[], waves: readonly SessionWave[]): DecisionItem[] {
  const openWaveTags = new Map(waves.filter((wave) => !FINAL_WAVE_STAGES.has(wave.stage)).map((wave) => [wave.id, wave.tag]))
  const contextOf = (task: FactoryListedTask) => (task.wave === null ? FAST_LANE : openWaveTags.get(task.wave) ?? null)
  return tasks.flatMap((task): DecisionItem[] => {
    const context = contextOf(task)
    const at = task.at ?? task.createdAt
    const id = taskDecisionId(task.id)
    if (context === null) return []
    if (isAsking(task)) {
      const question = task.question ?? ""
      return [{ kind: "coderQuestion", id, taskId: task.id, title: firstLine(question) || task.title, context, at, text: question }]
    }
    const isFastLane = task.wave === null
    if (!isFastLane || !isBlocked(task)) return []
    const why = task.interrupted ? "Interrupted: no runner holds it." : `Blocked${task.reason ? `: ${task.reason}` : ""}.`
    return [{ kind: "blockedTask", id, taskId: task.id, title: task.title, context, at, text: why }]
  })
}

const isAwaitingApproval = (card: PlanCard) => !card.isApproved && !card.hasStarted && !card.isCancelled && card.specifications.length > 0

function planApprovals(cards: readonly OverviewCard[]): DecisionItem[] {
  const plans = cards.filter((card): card is PlanCard => card.kind === "plan").filter(isAwaitingApproval)
  return plans.map((card) => ({
    kind: "planApproval", id: planDecisionId(card.id), planId: card.id, title: card.title,
    context: card.ideas.map((idea) => idea.title).join(", ") || "plan", at: card.plan.at,
    text: card.specifications.map((line) => `- ${line.specification.title ?? ""}`).join("\n"),
  }))
}

/** What waits on the owner: most blocking kind first, oldest first within a kind. */
export function decisionItems(cards: readonly OverviewCard[], tasks: readonly FactoryListedTask[], waves: readonly SessionWave[]): DecisionItem[] {
  const items = [...brainstormQuestions(cards), ...taskItems(tasks, waves), ...planApprovals(cards)]
  const kindRank = (item: DecisionItem) => KIND_ORDER.indexOf(item.kind)
  return items.toSorted((first, second) => kindRank(first) - kindRank(second) || first.at.localeCompare(second.at))
}

/** The letters of an ask's listed options `(a) … (b) …`, in order from `a`; [] unless at least two follow each other. */
export function answerOptions(text: string): string[] {
  const listed = [...text.matchAll(/(?:^|\s)\(([a-h])\)\s/g)].map((match) => match[1])
  const letters: string[] = []
  for (const letter of listed) {
    const expected = String.fromCharCode("a".charCodeAt(0) + letters.length)
    if (letter === expected) letters.push(letter)
  }
  return letters.length >= 2 ? letters : []
}

const MS_PER_MINUTE = 60_000

/** How long an item waits: minutes under an hour, hours under a day, days under a week, then weeks. */
export function ageLabel(at: string, nowMs: number): string {
  const minutes = Math.max(0, Math.floor((nowMs - Date.parse(at)) / MS_PER_MINUTE))
  if (Number.isNaN(minutes)) return ""
  if (minutes < 60) return `${minutes}m`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h`
  const days = Math.floor(hours / 24)
  return days < 7 ? `${days}d` : `${Math.floor(days / 7)}w`
}
