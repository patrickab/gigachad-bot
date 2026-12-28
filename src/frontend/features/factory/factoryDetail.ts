// The overview of a factory agent as markdown: an orchestrator, a wave's reviewer, a plan's architect or a scout.
import { orchestratorText, planStageText, reviewsText, section } from "agent-factory/detail-text"
import {
  compactStateLabel, formatCost, type FactoryOrchestrator, type FactoryPlan, type FactoryPlanSpecification, type FactoryPlanWave,
  type FactoryScout, type FactoryWaveDetail,
} from "@/lib/domain/factory"

export function orchestratorDetail(orchestrator: FactoryOrchestrator): string {
  return orchestratorText(orchestrator)
}

/** A wave's task reviews by time, then the reviews of the wave itself. */
export function reviewerDetail(wave: FactoryWaveDetail): string {
  const taskReviews = [...wave.taskReviews].sort((a, b) => a.at.localeCompare(b.at))
  const allReviews = [...taskReviews, ...wave.reviews]
  const cost = allReviews.reduce((total, review) => total + review.usage.cost, 0)
  return [`${allReviews.length} reviews · ${formatCost(cost)}`, reviewsText(taskReviews, wave.reviews)].join("\n\n")
}

function planTaskLine({ key, title, state, commit, files }: FactoryPlanWave["tasks"][number]): string {
  const commitPart = commit === null ? "" : ` ${commit.slice(0, 8)}`
  const filesPart = files.length ? ` (${files.join(", ")})` : ""
  return `  - ${key}: ${compactStateLabel(state)}${commitPart}, ${title}${filesPart}`
}

function planWaveLines(wave: FactoryPlanWave): string[] {
  return [`- ${wave.tag}: ${wave.stage}, ${formatCost(wave.cost)}`, ...wave.tasks.map(planTaskLine)]
}

function specificationMarkdown(specification: FactoryPlanSpecification, waves: FactoryPlanWave[]): string[] {
  const asked: [string, string[]][] = [
    ["Today", specification.today],
    ["Requirements", specification.requirements],
    ["Constraints", specification.constraints],
  ]
  const askedLines = asked.flatMap(([heading, entries]) =>
    entries.length ? [`### ${heading}`, ...entries.map((entry) => `- ${entry}`), ""] : [],
  )
  const servingWaves = waves.filter((wave) => specification.waves.includes(wave.tag))
  return [
    `## ${specification.id}: ${specification.title}`,
    "",
    `repo: ${specification.repo}`,
    "",
    ...askedLines,
    "### State",
    `cost: ${formatCost(specification.cost)}`,
    ...servingWaves.flatMap(planWaveLines),
    "",
  ]
}

export function scoutDetail({ concern, questions, state, error, report }: Pick<FactoryScout, "concern" | "questions" | "state" | "error" | "report">): string {
  const questionLines = questions.map((question) => `- ${question.trim()}`)
  return [
    `state: ${state}`,
    `## Concern\n\n${concern.trim()}`,
    ...(questionLines.length ? [section("Questions", questionLines, "\n")] : []),
    ...(error ? [`## Error\n\n${error.trim()}`] : []),
    `## Report\n\n${report?.trim() || "_not written yet_"}`,
  ].join("\n\n")
}

/** The plan's stage, then by specification what was asked and where it stands, then the waves serving none. A wave counts whole in each specification it serves. */
export function planDetail(plan: FactoryPlan): string {
  const specificationLines = plan.specifications.length
    ? plan.specifications.flatMap((specification) => specificationMarkdown(specification, plan.waves))
    : ["_no specifications yet_", ""]
  const wavesWithoutSpecification = plan.waves.filter((wave) => wave.specifications.length === 0)
  const wavesWithoutSpecificationLines = wavesWithoutSpecification.length
    ? ["## Waves serving no specification", "", ...wavesWithoutSpecification.flatMap(planWaveLines), ""]
    : []
  const lines = [`stage: ${planStageText(plan)}`, "", ...specificationLines, ...wavesWithoutSpecificationLines]
  return lines.join("\n").replace(/\n+$/, "")
}
