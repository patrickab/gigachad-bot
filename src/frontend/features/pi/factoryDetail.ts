// Pure markdown builders for the factory's agent windows (features/factory AgentWindow): an
// orchestrator's contracts, tasks and questions, a wave's reviews, a plan by specification, a scout's concern and report.
// Ported from the factory's own text (agent-factory src/task-detail.ts).
// - A wave counts whole in every specification it serves, so specification costs need not add up to the plan's
// - An unknown cost renders as `formatCost`'s unknown mark, never as 0
import type { FactoryOrchestrator, FactoryPlan, FactoryPlanSpecification, FactoryPlanWave, FactoryWaveDetail, FactoryWaveReview } from "@/lib/domain/factory"
import { formatCost } from "./subagents"

const NONE = "_none_"

/** The part of `scouts.get`'s scout (agent-factory `ScoutView`) a scout's window shows; not in the synced answer types. */
export interface FactoryScout {
  id: string
  concern: string
  questions: string[]
  state: string
  /** Why it failed; null otherwise. */
  error: string | null
  /** Null before the scout is done. */
  report: string | null
}

function section(heading: string, entries: string[], separator: string): string {
  return `## ${heading}\n\n${entries.length ? entries.join(separator) : NONE}`
}

/** ` · HH:MM` of an ISO time in local time, "" when it does not parse. */
function clock(at: string): string {
  const time = new Date(at)
  if (Number.isNaN(time.getTime())) return ""
  const pad = (value: number) => String(value).padStart(2, "0")
  return ` · ${pad(time.getHours())}:${pad(time.getMinutes())}`
}

/** An orchestrator for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked with its answers. */
export function orchestratorDetail(orchestrator: FactoryOrchestrator): string {
  const contracts = orchestrator.contracts.map(
    ({ name, op }) => `**${name}**\n\n\`\`\`json\n${JSON.stringify(op, null, 2)}\n\`\`\``,
  )
  const tasks = orchestrator.tasks.map(({ key, title }) => `- **${key}** ${title}`)
  const questions = orchestrator.questions.map(
    ({ task, question, answer }) =>
      `**← task ${task} asks**\n\n${question.trim()}\n\n**→ answer**\n\n${answer.trim() || "_none yet_"}`,
  )
  return [
    section("Contracts", contracts, "\n\n"),
    section("Tasks", tasks, "\n"),
    section("Questions", questions, "\n\n"),
  ].join("\n\n")
}

function findingLine({ severity, file, line, text }: FactoryWaveReview["findings"][number]): string {
  const place = line === null ? file : `${file}:${line}`
  return `- ${severity} \`${place}\` ${text}`
}

function reviewBlock(review: FactoryWaveReview, keyPrefix: string): string {
  const heading = `**${keyPrefix}round ${review.round} · ${review.verdict}**${clock(review.at)}`
  const findings = review.findings.map(findingLine)
  return findings.length ? `${heading}\n\n${findings.join("\n")}` : heading
}

/** A wave's reviewer: its task reviews, then its wave reviews, each with findings. */
export function reviewerDetail(wave: FactoryWaveDetail): string {
  const taskReviews = [...wave.taskReviews].sort((a, b) => a.at.localeCompare(b.at))
  const allReviews = [...taskReviews, ...wave.reviews]
  const cost = allReviews.reduce((total, review) => total + review.usage.cost, 0)
  return [
    `${allReviews.length} reviews · ${formatCost(cost)}`,
    section("Task reviews", taskReviews.map((review) => reviewBlock(review, `${review.key} · `)), "\n\n"),
    section("Wave reviews", wave.reviews.map((review) => reviewBlock(review, "")), "\n\n"),
  ].join("\n\n")
}

function planTaskLine({ key, title, state, commit, files }: FactoryPlanWave["tasks"][number]): string {
  const commitPart = commit === null ? "" : ` ${commit.slice(0, 8)}`
  const filesPart = files.length ? ` (${files.join(", ")})` : ""
  return `  - ${key}: ${state}${commitPart}, ${title}${filesPart}`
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

/** A scout: its state, concern and questions, then its report once written. */
export function scoutDetail({ concern, questions, state, error, report }: FactoryScout): string {
  const questionLines = questions.map((question) => `- ${question.trim()}`)
  return [
    `state: ${state}`,
    `## Concern\n\n${concern.trim()}`,
    ...(questionLines.length ? [section("Questions", questionLines, "\n")] : []),
    ...(error ? [`## Error\n\n${error.trim()}`] : []),
    `## Report\n\n${report?.trim() || "_not written yet_"}`,
  ].join("\n\n")
}

/** The plan's stage in one line, as the factory's `plans.get` words it. */
function planStageLine({ stage, landed, landingFailure }: FactoryPlan): string {
  if (stage === "landed" && landed !== null) return `landed ${landed.commit.slice(0, 8)} on ${landed.target}`
  if (stage === "landing_failed" && landingFailure !== null) return `landing failed: ${landingFailure.reason}`
  return "open"
}

/** The plan's stage, then by specification what was asked and where it stands, then the waves serving no specification. */
export function planDetail(plan: FactoryPlan): string {
  const specificationLines = plan.specifications.length
    ? plan.specifications.flatMap((specification) => specificationMarkdown(specification, plan.waves))
    : ["_no specifications yet_", ""]
  const wavesWithoutSpecification = plan.waves.filter((wave) => wave.specifications.length === 0)
  const wavesWithoutSpecificationLines = wavesWithoutSpecification.length
    ? ["## Waves serving no specification", "", ...wavesWithoutSpecification.flatMap(planWaveLines), ""]
    : []
  const lines = [`stage: ${planStageLine(plan)}`, "", ...specificationLines, ...wavesWithoutSpecificationLines]
  return lines.join("\n").replace(/\n+$/, "")
}
