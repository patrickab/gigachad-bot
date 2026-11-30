import { describe, expect, it } from "vitest"
import type { FactoryOrchestrator, FactoryPlan, FactoryPlannedWave, FactoryPlanWave, FactoryWaveDetail, FactoryWaveReview } from "@/lib/domain/factory"
import { orchestratorDetail, planDetail, plannerDetail, reviewerDetail } from "../factoryDetail"
import { formatCost } from "../subagents"

const orchestrator = (overrides: Partial<FactoryOrchestrator> = {}): FactoryOrchestrator => ({
  wave: "w1", tag: "team/w1", plan: "team/plan", tier: "small", usage: null, context: null, time: 0, doing: null,
  contracts: [], tasks: [], questions: [], ...overrides,
})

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

const usage = (cost: number) => ({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost })
const review = (overrides: Partial<FactoryWaveReview>): FactoryWaveReview => ({
  round: 1, at: "2024-01-01T10:05:00", sessionId: null, model: null, verdict: "approved", status: "done",
  findings: [], usage: usage(0), wallMs: 0, ...overrides,
})

describe("reviewerDetail", () => {
  it("sums the cost and lists task reviews before wave reviews with their findings", () => {
    const wave = {
      tag: "team/w1",
      taskReviews: [{ ...review({ round: 2, verdict: "rejected", usage: usage(1.25), findings: [
        { severity: "major", file: "src/a.ts", line: 12, text: "off by one" },
        { severity: "minor", file: "src/b.ts", line: null, text: "naming" },
      ] }), key: "types", taskId: "t1" }],
      reviews: [review({ usage: usage(0.5) })],
    } as unknown as FactoryWaveDetail
    const text = reviewerDetail(wave)
    expect(text.startsWith("2 reviews · $1.75")).toBe(true)
    expect(isAscending(indexesOf(text, ["## Task reviews", "**types · round 2 · rejected** · 10:05", "- major `src/a.ts:12` off by one", "- minor `src/b.ts` naming", "## Wave reviews", "**round 1 · approved** · 10:05"]))).toBe(true)
  })
})

const planned = (overrides: Partial<FactoryPlannedWave>): FactoryPlannedWave => ({
  tag: "m1/a", title: "first", goals: ["g1"], scope: "Scope A.", after: [], reading: [], tasks: [],
  orchestrated: true, state: "planned", wave: null, waits: [], ...overrides,
})

describe("plannerDetail", () => {
  it("says when there is no execution plan", () => {
    expect(plannerDetail({ store: "team/plan", at: null, goals: [], waves: [], execution: null })).toBe("_no execution plan yet_")
  })

  it("lists every entry", () => {
    const plan: FactoryPlan = { store: "team/plan", at: null, goals: [], waves: [], execution: { at: "2024-01-01T09:30:00", by: "planner", waves: [
      planned({}),
      planned({ tag: "m1/b", title: "second", after: ["m1/a"], waits: ["m1/a"], thinking: "high", orchestrated: false, state: "building", wave: "w2",
        tasks: ["notes", { key: "api", title: "feat: api" }], reading: ["docs/x.md"], scope: "Scope B." }),
    ] } }
    const text = plannerDetail(plan)
    expect(text.startsWith("execution plan written by the planner · 09:30")).toBe(true)
    expect(text).toContain("### m1/a: first\n- state: planned\n- goals: g1\n- after: none\n- orchestrator: yes\n- tasks: none\n- reading: none\n\nScope A.")
    expect(text).toContain("### m1/b: second\n- state: building (w2)\n- goals: g1\n- after: m1/a, waits for m1/a\n- orchestrator: no, tasks only\n- thinking: high\n- tasks:\n  - notes: written task\n  - api: feat: api\n- reading: docs/x.md\n\nScope B.")
  })
})

const planWave = (overrides: Partial<FactoryPlanWave>): FactoryPlanWave => ({
  id: "w1", tag: "m1/a", title: "first", stage: "merged", goals: ["g1"], cost: 1.5, tasks: [], ...overrides,
})

describe("planDetail", () => {
  it("lists each goal with what was asked and its waves, then goalless waves, then the execution plan", () => {
    const plan: FactoryPlan = {
      store: "team/plan", at: null,
      goals: [
        { id: "g1", title: "Speed", today: ["slow"], requirements: ["fast"], constraints: ["cheap"], cost: 1.5, waves: ["m1/a"] },
        { id: "g2", title: "Docs", requirements: ["write"], cost: 0.25, waves: ["m1/b"] },
      ],
      waves: [
        planWave({ tasks: [
          { key: "api", title: "feat: api", state: "done", commit: "0123456789abcdef", files: ["a.ts", "b.ts"] },
          { key: "ui", title: "feat: ui", state: "pending", commit: null, files: [] },
        ] }),
        planWave({ id: "w2", tag: "m1/b", title: "second", stage: "building", goals: ["g2"], cost: 0.25 }),
        planWave({ id: "w3", tag: "misc", title: "third", stage: "queued", goals: [], cost: 0 }),
      ],
      execution: { at: "2024-01-01T09:30:00", by: "planner", waves: [planned({})] },
    }
    const text = planDetail(plan)
    expect(text).toContain([
      "## g1: Speed", "", "### Today", "- slow", "", "### Requirements", "- fast", "", "### Constraints", "- cheap", "",
      "### State", `cost: ${formatCost(1.5)}`, `- m1/a: merged, ${formatCost(1.5)}`,
      "  - api: done 01234567, feat: api (a.ts, b.ts)", "  - ui: pending, feat: ui", "",
      "## g2: Docs", "", "### Requirements", "- write", "", "### State", `cost: ${formatCost(0.25)}`, `- m1/b: building, ${formatCost(0.25)}`, "",
      "## Waves serving no goal", "", `- misc: queued, ${formatCost(0)}`, "",
      "## Execution plan", "",
    ].join("\n"))
    expect(text.endsWith(`## Execution plan\n\n${plannerDetail(plan)}`.replace(/\n+$/, ""))).toBe(true)
    expect(text.startsWith("## g1: Speed")).toBe(true)
  })

  it("says when there are no goals and no execution plan", () => {
    const text = planDetail({ store: "team/plan", at: null, goals: [], waves: [], execution: null })
    expect(text).toBe("_no goals yet_\n\n## Execution plan\n\n_no execution plan yet_")
  })
})
