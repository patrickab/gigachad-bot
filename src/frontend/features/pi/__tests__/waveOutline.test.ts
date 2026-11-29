import { describe, expect, it } from "vitest"
import { outlineOfWaves } from "@/features/pi/waveOutline"
import type { FactoryOrchestrator, FactoryScout, FactoryWave, FactoryWaveTask } from "@/lib/domain/factory"

function waveTask(key: string, fields: Partial<FactoryWaveTask> = {}): FactoryWaveTask {
  return { id: key, key, title: key, after: [], stackedOn: [], taskId: null, sessionId: null, state: "pending", interrupted: false, usage: null, time: 0, context: null, ...fields }
}

function factoryWave(id: string, fields: Partial<FactoryWave> = {}): FactoryWave {
  return {
    id, repo: "/git/repo", tag: `p/${id}`, plan: null, title: id, request: "", branch: `master-p-${id}`, target: "master",
    origin: null, createdAt: "2026-01-01T00:00:00Z", after: [], stackedOn: [], stage: "building", stages: [], reason: null, detail: null, heldBy: [], running: true, interrupted: false,
    stuck: false, attention: false, tasks: [], scouts: [], counts: { total: 0, done: 0 }, reviews: [], gates: [], merge: null, points: null, usage: null, silentSince: null, actions: [], ...fields,
  }
}

const NOW = Date.parse("2026-01-01T00:08:30Z")
const labels = (waves: Parameters<typeof outlineOfWaves>[0], toggled: string[] = []) => outlineOfWaves(waves, new Set(toggled), NOW, {}).rows.map((row) => `${row.lead}${row.label}`)

const WAVES = [
  factoryWave("a", { tag: "plugin/m1/w1", stage: "merged", running: false, usage: { input: 1, output: 1, cost: 2 } }),
  factoryWave("b", {
    tag: "plugin/m1/w2", usage: { input: 1, output: 1, cost: 1.5 }, counts: { total: 3, done: 1 },
    tasks: [waveTask("rules", { state: "done", taskId: "t1" }), waveTask("readers", { state: "running", taskId: "t2" }), waveTask("cut", { after: ["readers"] })],
  }),
  factoryWave("c", { tag: "plugin/m2/w1", stage: "queued", running: false, after: ["b"], tasks: [waveTask("x")] }),
  factoryWave("d", { tag: "docs/w1", stage: "reviewing" }),
  factoryWave("e", { tag: "docs/w2", stage: "rejected", running: false }),
]

describe("outlineOfWaves", () => {
  it("nests the waves in their tags, joins a group of one into its wave, puts what needs the user first and folds what is finished", () => {
    expect(labels(WAVES)).toEqual([
      "├─ docs",
      "│  ├─ w2",
      "│  └─ w1",
      "└─ plugin",
      "   ├─ m1",
      "   │  ├─ w2",
      "   │  │  ├─ rules",
      "   │  │  ├─ readers",
      "   │  │  └─ cut",
      "   │  └─ 1 finished",
      "   └─ m2/w1",
    ])
  })

  it("opens and closes the toggled rows", () => {
    expect(labels(WAVES, ["group:docs", "wave:b", "wave:c", "finished:plugin/m1/"])).toEqual([
      "├─ docs",
      "└─ plugin",
      "   ├─ m1",
      "   │  ├─ w2",
      "   │  └─ 1 finished",
      "   │     └─ w1",
      "   └─ m2/w1",
      "      └─ x",
    ])
  })

  it("sums the spend, counts the coders and reviewers at work and the active waves, and gives every row its facts", () => {
    const { summary, rows } = outlineOfWaves(WAVES, new Set(), NOW, { t2: "opus" })
    expect(summary.map((item) => item.text)).toEqual(["$3.50", "2 workers", "4 active"])
    const facts = (label: string) => rows.find((row) => row.label === label)!.facts.map((item) => item.text)
    expect(facts("m1")).toEqual(["1/2 waves", "1 worker"])
    expect(rows.find((row) => row.label === "m1")).toMatchObject({ cost: "$3.50", time: "" })
    expect(facts("w2")).toEqual(["0/0 tasks", "rejected"])
    expect(rows.find((row) => row.key === "wave:b")!.facts.map((item) => item.text)).toEqual(["1/3 tasks", "1 worker"])
    expect(rows.find((row) => row.key === "wave:b")).toMatchObject({ cost: "$1.50", time: "8m" })
    expect(facts("m2/w1")).toEqual(["0/0 tasks", "after plugin/m1/w2"])
    expect(facts("cut")).toEqual(["after readers"])
    expect(rows.find((row) => row.label === "readers")).toMatchObject({ task: { repo: "/git/repo", taskId: "t2" }, mark: "working" })
    expect(facts("readers")).toEqual(["opus"])
  })
})

function orchestrator(fields: Partial<FactoryOrchestrator> = {}): FactoryOrchestrator {
  return { wave: "w1", tag: "p/w1", plan: "team/plan", tier: "huge", usage: null, context: null, time: 0, doing: null, contracts: [], tasks: [], questions: [], ...fields }
}

function scout(id: string, fields: Partial<FactoryScout> = {}): FactoryScout {
  return { id, concern: id, state: "running", usage: null, context: null, ...fields }
}

const outline = (waves: FactoryWave[], orchestrators?: FactoryOrchestrator[], models: Record<string, string> = {}) => outlineOfWaves(waves, new Set(), NOW, models, orchestrators)
const factTexts = (row: { facts: { text: string }[] }) => row.facts.map((item) => item.text)

describe("outlineOfWaves: stages, orchestrators, scouts and context", () => {
  it("names a wave's active stages as the view lists them", () => {
    const waveFacts = (fields: Partial<FactoryWave>) => factTexts(outline([factoryWave("w", { tag: "w", running: false, ...fields })]).rows[0])
    expect(waveFacts({ stages: ["orchestrating", "building"], counts: { total: 3, done: 1 } }).slice(0, 2)).toEqual(["1/3 tasks", "orchestrating, building"])
    expect(waveFacts({ stages: ["some-stage-the-frontend-never-heard-of"] })).toContain("some-stage-the-frontend-never-heard-of")
    expect(waveFacts({ stages: [] })).toEqual(["0/0 tasks"])
    expect(waveFacts({})).toEqual(["0/0 tasks"])
  })

  it.each([
    [
      { usage: { input: 1, output: 1, cost: 1.25 }, context: 84400, time: 510000, doing: "orchestrating" },
      { key: "orchestrator:w1", orchestrator: "w1", lead: "", toggle: null, task: null, mark: "working", cost: "$1.25", context: "84k", time: "8m", model: "huge", label: "orchestrator", title: "orchestrating p/w1" },
    ],
    [{ doing: "ruling" }, { mark: "working", title: "ruling p/w1" }],
    [{ doing: { task: "a" } }, { mark: "working", title: "answering a p/w1" }],
    [{ doing: null, usage: null, context: null, time: 0 }, { key: "orchestrator:w1", orchestrator: "w1", label: "orchestrator", model: "huge", mark: "waiting", title: "idle p/w1", cost: "", context: "", time: "" }],
  ] as [Partial<FactoryOrchestrator>, object][])("draws an orchestrator row %#", (fields, expected) => {
    const [row] = outline([], [orchestrator(fields)]).rows
    expect(row).toMatchObject(expected)
    expect(factTexts(row)).toEqual([])
  })

  it("puts the orchestrator rows before the tree, and none without orchestrators", () => {
    const keys = outline(WAVES, [orchestrator(), orchestrator({ wave: "w2" })]).rows.map((row) => row.key)
    expect(keys.slice(0, 2)).toEqual(["orchestrator:w1", "orchestrator:w2"])
    expect(keys.slice(2).some((key) => key.startsWith("orchestrator:"))).toBe(false)
    expect(outline(WAVES).rows.some((row) => row.orchestrator !== null)).toBe(false)
  })

  it("draws a wave's scouts under it, after its tasks", () => {
    const scouts = [
      scout("s1", { concern: "how the dock is laid out", usage: { input: 1, output: 1, cost: 0.16 }, context: 12400 }),
      scout("s2", { concern: "resize patterns", state: "failed" }),
    ]
    const [waveRow, first, second] = outline([factoryWave("w", { tag: "w", stage: "orchestrating", scouts })]).rows
    expect(waveRow).toMatchObject({ open: true, toggle: "wave:w" })
    expect(first).toMatchObject({ label: "scout", title: "how the dock is laid out", mark: "working", cost: "$0.16", context: "12k" })
    expect(second).toMatchObject({ label: "scout", title: "resize patterns", mark: "failed", cost: "", context: "" })
    expect(first.lead.endsWith("├─ ")).toBe(true)
    expect(second.lead.endsWith("└─ ")).toBe(true)
    expect([factTexts(first), factTexts(second)]).toEqual([[], ["failed"]])

    const [, taskRow, scoutRow] = outline([factoryWave("v", { tag: "v", tasks: [waveTask("t")], scouts: [scout("s")] })]).rows
    expect([taskRow.label, taskRow.lead.endsWith("├─ ")]).toEqual(["t", true])
    expect([scoutRow.label, scoutRow.lead.endsWith("└─ ")]).toEqual(["scout", true])
  })

  it.each([
    ["queued", "waiting", []],
    ["done", "done", []],
    ["cancelled", "cancelled", []],
    ["interrupted", "failed", ["interrupted"]],
  ] as [FactoryScout["state"], string, string[]][])("marks a %s scout %s", (state, mark, facts) => {
    const row = outline([factoryWave("w", { tag: "w", scouts: [scout("s", { state })] })]).rows[1]
    expect(row.mark).toBe(mark)
    expect(factTexts(row)).toEqual(facts)
  })

  it("shows a task's context and marks an open question without naming the state", () => {
    const tasks = [
      waveTask("a", { state: "running", context: 152300 }),
      waveTask("b", { state: "running", context: null }),
      waveTask("c", { state: "waiting_answer", taskId: "t9" }),
      waveTask("d", { state: "waiting_approve" }),
    ]
    const rows = outline([factoryWave("w", { tag: "w", tasks })], undefined, { t9: "opus" }).rows.slice(1)
    expect(rows.map((row) => row.context)).toEqual(["152k", "", "", ""])
    expect([rows[2].mark, factTexts(rows[2])]).toEqual(["question", ["opus"]])
    expect([rows[3].mark, factTexts(rows[3])]).toEqual(["attention", ["waiting approve"]])
  })

  it("sizes the context column to the widest context", () => {
    const tasks = [waveTask("a", { state: "running", context: 152300 })]
    expect(outline([factoryWave("w", { tag: "w", tasks })], [orchestrator({ context: 84400 })]).columns.context).toBe(4)
    expect(outline(WAVES).columns.context).toBe(0)
  })
})
