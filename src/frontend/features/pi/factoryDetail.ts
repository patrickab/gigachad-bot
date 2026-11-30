import type { FactoryOrchestrator, FactoryPlan, FactoryPlanGoal, FactoryPlannedWave, FactoryPlanWave, FactoryWaveDetail, FactoryWaveReview } from "@/lib/domain/factory"
import { formatCost } from "./subagents"

/** Pure markdown builders for the factory panel's detail windows, ported from the factory's own (agent-factory src/task-detail.ts). */

const NONE = "_none_"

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
  const cost = allReviews.reduce((total, review) => total + (review.usage?.cost ?? 0), 0)
  return [
    `${allReviews.length} reviews · ${formatCost(cost)}`,
    section("Task reviews", taskReviews.map((review) => reviewBlock(review, `${review.key} · `)), "\n\n"),
    section("Wave reviews", wave.reviews.map((review) => reviewBlock(review, "")), "\n\n"),
  ].join("\n\n")
}

function listOrNone(items: string[]): string {
  return items.length ? items.join(", ") : "none"
}

function plannedTaskLine(task: FactoryPlannedWave["tasks"][number]): string {
  return typeof task === "string" ? `  - ${task}: written task` : `  - ${task.key}: ${task.title}`
}

function plannedMarkdown(entry: FactoryPlannedWave): string[] {
  const state = entry.wave === null ? entry.state : `${entry.state} (${entry.wave})`
  const waits = entry.waits.length ? `, waits for ${entry.waits.join(", ")}` : ""
  return [
    `### ${entry.tag}: ${entry.title}`,
    `- state: ${state}`,
    `- goals: ${entry.goals.join(", ")}`,
    `- after: ${listOrNone(entry.after)}${waits}`,
    `- orchestrator: ${entry.orchestrated ? "yes" : "no, tasks only"}`,
    ...(entry.thinking === undefined ? [] : [`- thinking: ${entry.thinking}`]),
    entry.tasks.length ? "- tasks:" : "- tasks: none",
    ...entry.tasks.map(plannedTaskLine),
    `- reading: ${listOrNone(entry.reading)}`,
    "",
    entry.scope,
    "",
  ]
}

/** A plan's execution plan, entry by entry. */
export function plannerDetail(plan: FactoryPlan): string {
  const { execution } = plan
  if (execution === null) return "_no execution plan yet_"
  const entries = execution.waves.flatMap(plannedMarkdown).join("\n")
  return `execution plan written by the ${execution.by}${clock(execution.at)}\n\n${entries}`
}

function planTaskLine({ key, title, state, commit, files }: FactoryPlanWave["tasks"][number]): string {
  const commitPart = commit === null ? "" : ` ${commit.slice(0, 8)}`
  const filesPart = files.length ? ` (${files.join(", ")})` : ""
  return `  - ${key}: ${state}${commitPart}, ${title}${filesPart}`
}

function planWaveLines(wave: FactoryPlanWave): string[] {
  return [`- ${wave.tag}: ${wave.stage}, ${formatCost(wave.cost)}`, ...wave.tasks.map(planTaskLine)]
}

function goalMarkdown(goal: FactoryPlanGoal, waves: FactoryPlanWave[]): string[] {
  const asked: [string, string[] | undefined][] = [
    ["Today", goal.today],
    ["Requirements", goal.requirements],
    ["Constraints", goal.constraints],
  ]
  const askedLines = asked.flatMap(([heading, entries]) =>
    entries?.length ? [`### ${heading}`, ...entries.map((entry) => `- ${entry}`), ""] : [],
  )
  const servingWaves = waves.filter((wave) => goal.waves.includes(wave.tag))
  return [
    `## ${goal.id}: ${goal.title}`,
    "",
    ...askedLines,
    "### State",
    `cost: ${formatCost(goal.cost)}`,
    ...servingWaves.flatMap(planWaveLines),
    "",
  ]
}

/** The plan by goal (what was asked, then where it stands), the waves serving no goal, then the execution plan. */
export function planDetail(plan: FactoryPlan): string {
  const goalLines = plan.goals.length
    ? plan.goals.flatMap((goal) => goalMarkdown(goal, plan.waves))
    : ["_no goals yet_", ""]
  const goallessWaves = plan.waves.filter((wave) => wave.goals.length === 0)
  const goallessLines = goallessWaves.length
    ? ["## Waves serving no goal", "", ...goallessWaves.flatMap(planWaveLines), ""]
    : []
  const lines = [...goalLines, ...goallessLines, "## Execution plan", "", plannerDetail(plan)]
  return lines.join("\n").replace(/\n+$/, "")
}
