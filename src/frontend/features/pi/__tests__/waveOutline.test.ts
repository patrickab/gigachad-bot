import { describe, expect, it } from "vitest"
import { outlineOfWaves } from "@/features/pi/waveOutline"
import type { FactoryAdvisor, FactoryScout, FactoryWave, FactoryWaveTask } from "@/lib/domain/factory"

function waveTask(key: string, fields: Partial<FactoryWaveTask> = {}): FactoryWaveTask {
  return { key, title: key, after: [], taskId: null, sessionId: null, state: "pending", usage: null, ...fields }
}

function factoryWave(id: string, fields: Partial<FactoryWave> = {}): FactoryWave {
  return {
    id, repo: "/git/repo", tag: `p/${id}`, plan: null, title: id, request: "", branch: `master-p-${id}`, target: "master", base: "abc",
    origin: null, createdAt: "2026-01-01T00:00:00Z", stage: "building", reason: null, running: true, interrupted: false,
    tasks: [], counts: { total: 0, done: 0 }, reviews: [], gates: [], merge: null, remote: null, usage: null, actions: [], ...fields,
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

function advisor(fields: Partial<FactoryAdvisor> = {}): FactoryAdvisor {
  return { plan: "team/plan", tier: "huge", usage: null, context: null, time: 0, doing: null, waiting: { waves: 0, questions: 0 }, contracts: [], tasks: [], questions: [], ...fields }
}

function scout(id: string, fields: Partial<FactoryScout> = {}): FactoryScout {
  return { id, concern: id, state: "running", usage: null, context: null, ...fields }
}

const outline = (waves: FactoryWave[], advisors?: FactoryAdvisor[], models: Record<string, string> = {}) => outlineOfWaves(waves, new Set(), NOW, models, advisors)
const factTexts = (row: { facts: { text: string }[] }) => row.facts.map((item) => item.text)

describe("outlineOfWaves: stages, advisors, scouts and context", () => {
  it("names a wave's active stages as the view lists them", () => {
    const waveFacts = (fields: Partial<FactoryWave>) => factTexts(outline([factoryWave("w", { tag: "w", running: false, ...fields })]).rows[0])
    expect(waveFacts({ stages: ["advising", "building"], counts: { total: 3, done: 1 } }).slice(0, 2)).toEqual(["1/3 tasks", "advising, building"])
    expect(waveFacts({ stages: ["some-stage-the-frontend-never-heard-of"] })).toContain("some-stage-the-frontend-never-heard-of")
    expect(waveFacts({ stages: [] })).toEqual(["0/0 tasks"])
    expect(waveFacts({})).toEqual(["0/0 tasks"])
  })

  it.each([
    [
      { usage: { input: 1, output: 1, cost: 1.25 }, context: 84400, time: 510000, doing: "advising", tag: "p/w1", waiting: { waves: 1, questions: 2 } },
      { key: "advisor:team/plan", advisor: "team/plan", lead: "", toggle: null, task: null, mark: "working", cost: "$1.25", context: "84k", time: "8m", model: "huge", label: "advisor", title: "advising p/w1" },
      ["waiting: 1 wave, 2 questions"],
    ],
    [{ doing: { task: "outline" }, waiting: { waves: 0, questions: 1 } }, { title: "answering outline" }, ["waiting: 1 question"]],
    [{ doing: null, usage: null, context: null, time: 0 }, { mark: "waiting", title: "idle", cost: "", context: "", time: "" }, []],
  ] as [Partial<FactoryAdvisor>, object, string[]][])("draws an advisor row %#", (fields, expected, facts) => {
    const [row] = outline([], [advisor(fields)]).rows
    expect(row).toMatchObject(expected)
    expect(factTexts(row)).toEqual(facts)
  })

  it("puts the advisor rows before the tree, and none without advisors", () => {
    const keys = outline(WAVES, [advisor(), advisor({ plan: "other" })]).rows.map((row) => row.key)
    expect(keys.slice(0, 2)).toEqual(["advisor:team/plan", "advisor:other"])
    expect(keys.slice(2).some((key) => key.startsWith("advisor:"))).toBe(false)
    expect(outline(WAVES).rows.some((row) => row.advisor !== null)).toBe(false)
  })

  it("draws a wave's scouts under it, after its tasks", () => {
    const scouts = [
      scout("s1", { concern: "how the dock is laid out", usage: { input: 1, output: 1, cost: 0.16 }, context: 12400 }),
      scout("s2", { concern: "resize patterns", state: "failed" }),
    ]
    const [waveRow, first, second] = outline([factoryWave("w", { tag: "w", stage: "advising", scouts })]).rows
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
    expect(outline([factoryWave("w", { tag: "w", tasks })], [advisor({ context: 84400 })]).columns.context).toBe(4)
    expect(outline(WAVES).columns.context).toBe(0)
  })
})
