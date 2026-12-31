// What landed of a session's work, and how a picked option travels: as a chip of the composer, whose text answers the decision.
import type { SessionLanding } from "agent-factory/answers"
import type { ComposerChip } from "@/features/conversation/composer/composerChips"
import type { PlanCard } from "@/features/factory/panel/brainstormOverview"
import { answerLine, isAnswerTo, optionCode } from "@/features/threads/decisionAnswers"
import type { SessionDecision } from "@/lib/domain/threads"

export type LandedWork = { at: string } & ({ kind: "landing"; landing: SessionLanding } | { kind: "plan"; plan: PlanCard })

/** Two landings may share their second. */
export const workKey = (work: LandedWork): string =>
  work.kind === "plan" ? work.plan.id : [work.at, work.landing.repo, work.landing.commit ?? work.landing.title].join(" ")

/** The plan's landing, nothing while a specification of it is open. */
function landedPlan(plan: PlanCard): LandedWork[] {
  const endedMs = plan.tree.summary.span?.endedMs
  const isLanded = plan.hasStarted && !plan.isBuilding && !plan.isCancelled && plan.landedCount === plan.specifications.length
  return isLanded && endedMs ? [{ kind: "plan", at: new Date(endedMs).toISOString(), plan }] : []
}

/** Newest first. */
export function landedWork(landings: readonly SessionLanding[], plans: readonly PlanCard[]): LandedWork[] {
  const landed: LandedWork[] = [...landings.map((landing) => ({ kind: "landing" as const, at: landing.at, landing })), ...plans.flatMap(landedPlan)]
  return landed.sort((first, second) => Date.parse(second.at) - Date.parse(first.at))
}

/** The chip that answers `decision` with its option at `index`. */
export const answerChip = (decision: SessionDecision, index: number): Pick<ComposerChip, "label" | "text"> => ({
  label: `${decision.code} · ${optionCode(index)}`,
  text: answerLine(decision, index),
})

/** The staged answer to `decision`, whatever its option. */
export const stagedAnswer = (decision: SessionDecision, chips: readonly ComposerChip[]): ComposerChip | undefined =>
  chips.find(({ text }) => isAnswerTo(decision, text))
