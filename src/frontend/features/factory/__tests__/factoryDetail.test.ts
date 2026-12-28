// @vitest-environment node
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { describe, expect, it } from "vitest"
import { formatCost } from "@/lib/domain/factory"
import type { FactoryOrchestrator, FactoryPlan, FactoryPlanSpecification, FactoryPlanWave, FactoryWaveDetail, FactoryWaveReview } from "@/lib/domain/factory"
import { orchestratorDetail, planDetail, reviewerDetail, scoutDetail } from "../factoryDetail"
import { factoryScout } from "./factoryTask"

const WAVES_SAMPLE = ANSWER_SAMPLES["waves.list"]
const PLAN_SAMPLE = ANSWER_SAMPLES["plans.get"]
const [SAMPLE_WAVE] = WAVES_SAMPLE.waves
const SAMPLE_ORCHESTRATOR_AGENT = WAVES_SAMPLE.agents.rows.find((agent) => agent.type === "orchestrator")!

/** The sample holds no orchestrator, only its agent row. */
const orchestrator = (overrides: Partial<FactoryOrchestrator> = {}): FactoryOrchestrator => {
  const { agent, usage, context, time } = SAMPLE_ORCHESTRATOR_AGENT
  return {
    wave: SAMPLE_WAVE.id, tag: SAMPLE_WAVE.tag, plan: SAMPLE_WAVE.plan!, agent, usage, context, time: time ?? 0, doing: null,
    contracts: [], tasks: [], questions: [], ...overrides,
  }
}

const indexesOf = (text: string, parts: string[]) => parts.map((part) => text.indexOf(part))
const isAscending = (indexes: number[]) => indexes.every((index, i) => index >= 0 && (i === 0 || index > indexes[i - 1]))

describe("orchestratorDetail", () => {
  it("writes contracts, tasks and trimmed questions in order", () => {
    const text = orchestratorDetail(orchestrator({
      contracts: [{ name: "api", op: { op: "write_doc", text: "T" } }, { name: "ui", op: { op: "add", path: "row" } }],
      tasks: [{ key: "types", title: "feat: types" }, { key: "outline", title: "feat: outline" }],
      questions: [{ task: "outline", question: " which order? ", answer: " cost first " }, { task: "types", question: "optional?", answer: "" }],
    }))
    expect(isAscending(indexesOf(text, ["## Contracts", "## Tasks", "## Questions"]))).toBe(true)
    expect(isAscending(indexesOf(text, ["**api**", "```json\n{", '"op": "write_doc"', "**ui**"]))).toBe(true)
    expect(isAscending(indexesOf(text, ["- **types** feat: types\n- **outline** feat: outline"]))).toBe(true)
    expect(isAscending(indexesOf(text, ["**← task outline asks**\n\nwhich order?\n\n**→ answer**\n\ncost first", "**← task types asks**"]))).toBe(true)
    expect(text).toContain("optional?\n\n**→ answer**\n\n_none yet_")
  })

  it("marks empty sections", () => {
    expect(orchestratorDetail(orchestrator())).toBe("## Contracts\n\n_none_\n\n## Tasks\n\n_none_\n\n## Questions\n\n_none_")
  })
})

const usage = (cost: number) => ({ ...SAMPLE_WAVE.usage!, cost })
/** The sample holds no review, only the reviewer's agent row. */
const review = (overrides: Partial<FactoryWaveReview>): FactoryWaveReview => ({
  round: 1, at: "2024-01-01T10:05:00", sessionId: null, agent: WAVES_SAMPLE.agents.rows.find((agent) => agent.type === "reviewer")!.agent!,
  verdict: "approved", status: "done", findings: [], usage: usage(0), wallMs: 0, ...overrides,
})

describe("reviewerDetail", () => {
  it("sums the cost and lists task reviews before wave reviews with their findings", () => {
    const wave: FactoryWaveDetail = {
      ...SAMPLE_WAVE,
      tasks: SAMPLE_WAVE.tasks.map((task) => ({ ...task, request: "" })),
      contracts: [],
      taskReviews: [{ ...review({ round: 2, verdict: "rejected", usage: usage(1.25), findings: [
        { severity: "high", file: "src/a.ts", line: 12, text: "off by one" },
        { severity: "medium", file: "src/b.ts", line: null, text: "naming" },
      ] }), key: "types", taskId: "t1" }],
      reviews: [review({ usage: usage(0.5) })],
    }
    const text = reviewerDetail(wave)
    expect(text.startsWith("2 reviews · $1.75")).toBe(true)
    expect(isAscending(indexesOf(text, ["## Task reviews", "**types · round 2 · rejected** · 10:05", "- high `src/a.ts:12` off by one", "- medium `src/b.ts` naming", "## Wave reviews", "**round 1 · approved** · 10:05"]))).toBe(true)
  })

  it("names today's severities for the reviews of an older factory release", () => {
    const older = review({ findings: ["blocker", "major", "minor"].map((severity) => ({ severity, file: "a.ts", line: 1, text: "x" })) as unknown as FactoryWaveReview["findings"] })
    const wave: FactoryWaveDetail = { ...SAMPLE_WAVE, tasks: [], contracts: [], taskReviews: [{ ...older, key: "types", taskId: "t1" }], reviews: [older] }
    const listed = "- critical `a.ts:1` x\n- high `a.ts:1` x\n- medium `a.ts:1` x"
    expect(reviewerDetail(wave).split(listed)).toHaveLength(3)
  })

  it("shows each interface check, a failed one with its screenshot and detail, and nothing for a review without checks", () => {
    const checked = review({ uiChecks: [
      { check: "opens the menu", result: "passed" },
      { check: "saves the draft", result: "failed", screenshot: "/shots/save.jpg", detail: "no toast" },
    ] })
    const wave: FactoryWaveDetail = { ...SAMPLE_WAVE, tasks: [], contracts: [], taskReviews: [], reviews: [checked, review({ round: 2 })] }
    expect(reviewerDetail(wave).split("## Wave reviews\n\n")[1]).toBe([
      "**round 1 · approved** · 10:05",
      "- UI passed opens the menu\n- UI failed saves the draft · screenshot `/shots/save.jpg`: no toast",
      "**round 2 · approved** · 10:05",
    ].join("\n\n"))
  })
})

describe("scoutDetail", () => {
  it.each([
    ["a finished one with its questions and report", factoryScout({ concern: " Where? ", questions: [" Which file? ", "Since when?"], report: " In a.ts.\n" }),
      "state: done\n\n## Concern\n\nWhere?\n\n## Questions\n\n- Which file?\n- Since when?\n\n## Report\n\nIn a.ts."],
    ["a failed one with its error", factoryScout({ concern: "Where?", state: "failed", error: "timed out\n", report: null }),
      "state: failed\n\n## Concern\n\nWhere?\n\n## Error\n\ntimed out\n\n## Report\n\n_not written yet_"],
  ])("writes %s", (_, scout, expected) => {
    expect(scoutDetail(scout)).toBe(expected)
  })
})

const [SAMPLE_PLAN_WAVE] = PLAN_SAMPLE.waves
const planWave = (overrides: Partial<FactoryPlanWave>): FactoryPlanWave => ({
  ...SAMPLE_PLAN_WAVE, id: "w1", tag: "m1/a", title: "first", stage: "merged", specifications: ["specification-1"], cost: 1.5, tasks: [], ...overrides,
})

const specification = (overrides: Partial<FactoryPlanSpecification>): FactoryPlanSpecification => ({
  ...PLAN_SAMPLE.specifications[0], id: "specification-1", title: "Speed", repo: "/home/u/git/repo", today: [], requirements: [], constraints: [], from: [], cost: 0, waves: [],
  ...overrides,
})

const openPlan = (overrides: Partial<FactoryPlan> = {}): FactoryPlan => ({
  ...PLAN_SAMPLE, plan: "team/plan", stage: "open", landed: null, landingFailure: null, minorsWaves: [], specifications: [], waves: [], ...overrides,
})

describe("planDetail", () => {
  it("lists the stage, each specification with what was asked and its waves, then waves serving none", () => {
    const plan = openPlan({
      specifications: [
        specification({ today: ["slow"], requirements: ["fast"], constraints: ["cheap"], cost: 1.5, waves: ["m1/a"] }),
        specification({ id: "specification-2", title: "Docs", requirements: ["write"], cost: 0.25, waves: ["m1/b"] }),
      ],
      waves: [
        planWave({ tasks: [
          { key: "api", title: "feat: api", state: "done", commit: "0123456789abcdef", files: ["a.ts", "b.ts"] },
          { key: "ui", title: "feat: ui", state: "pending", commit: null, files: [] },
        ] }),
        planWave({ id: "w2", tag: "m1/b", title: "second", stage: "building", specifications: ["specification-2"], cost: 0.25 }),
        planWave({ id: "w3", tag: "misc", title: "third", stage: "queued", specifications: [], cost: 0 }),
      ],
    })
    expect(planDetail(plan)).toBe([
      "stage: open", "",
      "## specification-1: Speed", "", "repo: /home/u/git/repo", "",
      "### Today", "- slow", "", "### Requirements", "- fast", "", "### Constraints", "- cheap", "",
      "### State", `cost: ${formatCost(1.5)}`, `- m1/a: merged, ${formatCost(1.5)}`,
      "  - api: done 01234567, feat: api (a.ts, b.ts)", "  - ui: pending, feat: ui", "",
      "## specification-2: Docs", "", "repo: /home/u/git/repo", "",
      "### Requirements", "- write", "", "### State", `cost: ${formatCost(0.25)}`, `- m1/b: building, ${formatCost(0.25)}`, "",
      "## Waves serving no specification", "", `- misc: queued, ${formatCost(0)}`,
    ].join("\n"))
  })

  it.each([
    [openPlan(), "stage: open\n\n_no specifications yet_"],
    [openPlan({ stage: "landed", landed: { target: "main", commit: "0123456789abcdef", at: "" } }), "stage: landed 01234567 on main\n\n_no specifications yet_"],
    [openPlan({ stage: "landing_failed", landingFailure: { reason: "conflict", at: "" } }), "stage: landing failed: conflict\n\n_no specifications yet_"],
  ])("words the stage of a plan without specifications", (plan, expected) => {
    expect(planDetail(plan)).toBe(expected)
  })
})
