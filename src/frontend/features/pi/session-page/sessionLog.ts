// What a session's log shows, and how a picked option travels: as a chip of the composer, whose text answers the decision.
import type { SessionLanding } from "agent-factory/answers"
import type { ComposerChip } from "@/features/conversation/composer/composerChips"
import type { PlanCard } from "@/features/factory/panel/brainstormOverview"
import { answerLine, isAnswerTo, optionCode } from "@/features/threads/decisionAnswers"
import type { SessionDecision, SessionLogEntry } from "@/lib/domain/threads"

export type LogEvent = { at: string } & (
  | { kind: "report"; report: SessionLogEntry }
  | { kind: "landing"; landing: SessionLanding }
  | { kind: "decision"; decision: SessionDecision }
  | { kind: "plan"; plan: PlanCard }
)

export interface LogDay {
  day: string
  events: LogEvent[]
}

const dayOf = (at: string): string => new Date(at).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric" })

/** The plan's landing as an event, nothing while a specification of it is open. */
function landedPlan(plan: PlanCard): LogEvent[] {
  const endedMs = plan.tree.summary.span?.endedMs
  const isLanded = plan.hasStarted && !plan.isBuilding && !plan.isCancelled && plan.landedCount === plan.specifications.length
  return isLanded && endedMs ? [{ kind: "plan", at: new Date(endedMs).toISOString(), plan }] : []
}

/** Newest first, by local day; left out are reports without anything done and open decisions. */
export function logDays(reports: readonly SessionLogEntry[], decisions: readonly SessionDecision[], landings: readonly SessionLanding[], plans: readonly PlanCard[] = []): LogDay[] {
  const events: LogEvent[] = [
    ...reports.filter(({ done }) => done).map((report) => ({ kind: "report" as const, at: report.at, report })),
    ...decisions.flatMap((decision) => decision.answeredAt ? [{ kind: "decision" as const, at: decision.answeredAt, decision }] : []),
    ...landings.map((landing) => ({ kind: "landing" as const, at: landing.at, landing })),
    ...plans.flatMap(landedPlan),
  ]
  const newestFirst = events.sort((first, second) => Date.parse(second.at) - Date.parse(first.at))
  return [...Map.groupBy(newestFirst, ({ at }) => dayOf(at))].map(([day, ofDay]) => ({ day, events: ofDay }))
}

/** The chip that answers `decision` with its option at `index`. */
export const answerChip = (decision: SessionDecision, index: number): Pick<ComposerChip, "label" | "text"> => ({
  label: `${decision.code} · ${optionCode(index)}`,
  text: answerLine(decision, index),
})

/** The staged answer to `decision`, whatever its option. */
export const stagedAnswer = (decision: SessionDecision, chips: readonly ComposerChip[]): ComposerChip | undefined =>
  chips.find(({ text }) => isAnswerTo(decision, text))
