import { describe, expect, it } from "vitest"
import type { FactoryOrchestrator, FactoryPlan, FactoryPlannedWave, FactoryWaveDetail, FactoryWaveReview } from "@/lib/domain/factory"
import { orchestratorDetail, plannerDetail, reviewerDetail } from "../factoryDetail"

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
