import { describe, expect, it } from "vitest"
import type {
  Brainstorm, BrainstormItem, BrainstormLogs, BrainstormRecord, GraphNode, GraphNodeKind, GraphStatus,
} from "@/lib/domain/brainstorm"
import { brainstormOverview, type IdeaCard, type OverviewCard, type PlanCard } from "../brainstormOverview"

const META = { seq: 1, at: "2026-01-01T00:00:00Z", by: "user" }

const idea = (id: string, fields: Partial<BrainstormItem<"idea">> = {}): BrainstormItem<"idea"> =>
  ({ ...META, id, title: id, text: "", priority: 0, parked: "no", from: [], ...fields })
const question = (id: string, from: string[]): BrainstormItem<"question"> => ({ ...META, id, title: id, text: "", from })
const decision = (id: string, from: string[], by = "user"): BrainstormItem<"decision"> =>
  ({ ...META, id, by, title: id, text: "", priority: 0, from })
const plan = (id: string, fields: Partial<BrainstormItem<"plan">> = {}): BrainstormItem<"plan"> =>
  ({ ...META, id, plan_name: id, approved: "yes", architect: "no", factory_plans: [], priority: 0, from: [], ...fields })
const specification = (id: string, planName: string, repo: string, from: string[] = []): BrainstormItem<"specification"> =>
  ({ ...META, id, plan_name: planName, title: id, repo, today: [], requirements: [], constraints: [], priority: 0, from })
const point = (id: string, state: BrainstormItem<"point">["state"], from: string[]): BrainstormItem<"point"> =>
  ({ ...META, id, key: id, kind: "minor", state, text: "", file: "", line: 0, waveId: "", wave: "", task: "", why: "", from })
const feedback = (id: string, from: string[]): BrainstormItem<"feedback"> =>
  ({ ...META, id, kind: "", what: "", cost: "", suggestion: "", task: "", wave: "", from })

const graphNode = (kind: string, id: string, from: string[], fields: Partial<GraphNode> = {}): GraphNode => ({
  kind: kind as GraphNodeKind, id, title: id, state: null, cost: 0, tokens: { input: 0, output: 0 }, from, missing: [],
  status: "open" as GraphStatus, needsOwner: false, ...fields,
})

type AnyItem = BrainstormItem<BrainstormRecord> & { from: string[] }

/** One record node per item (status from `statuses`) but those of `idsWithoutNode`, plus `extraNodes`. */
function brainstormOf(
  items: Partial<Record<BrainstormRecord, AnyItem[]>>, extraNodes: GraphNode[] = [], statuses: Record<string, GraphStatus> = {},
  idsWithoutNode: string[] = [],
): Brainstorm {
  const records: BrainstormRecord[] = ["idea", "question", "decision", "plan", "specification", "point", "feedback"]
  const logs = Object.fromEntries(records.map((record) => [record, { seq: 1, items: items[record] ?? [] }])) as unknown as BrainstormLogs
  const recordNodes = records.flatMap((record) =>
    (items[record] ?? [])
      .filter((item) => !idsWithoutNode.includes(item.id))
      .map((item) => graphNode(record, item.id, item.from, { status: statuses[item.id] ?? "open" })))
  return { repo: "/home/me/git/gigachad-bot", store: "store", logs, graph: { nodes: [...recordNodes, ...extraNodes], roots: [] } }
}

const FIXTURE = brainstormOf(
  {
    idea: [
      idea("parkedWithQuestion", { parked: "yes", priority: 9 }),
      idea("waitingIdea"),
      idea("lowIdea", { priority: 1 }),
      idea("highIdea", { priority: 5 }),
      idea("landedIdeaOld", { at: "2026-01-02" }),
      idea("landedIdeaNew", { at: "2026-01-03" }),
      idea("withoutNode"),
    ],
    question: [
      question("parkedQuestion", ["parkedWithQuestion"]),
      question("openQuestion", ["waitingIdea"]),
      question("answeredQuestion", ["highIdea"]),
      question("danglingQuestion", ["ghost"]),
    ],
    decision: [
      decision("answer", ["answeredQuestion"]),
      decision("ownerDecision", ["highIdea"], "supervisor"),
      decision("architectDecision", ["highIdea"], "architect"),
      decision("orchestratorDecision", ["building"], "orchestrator"),
    ],
    plan: [
      plan("notStarted", { at: "2026-01-05" }),
      plan("unapproved", { approved: "no" }),
      plan("building", { factory_plans: ["other/building", "repoA/building"], priority: 2 }),
      plan("landedPlan", { factory_plans: ["gigachad-bot/landedPlan"], at: "2026-01-01" }),
    ],
    specification: [
      specification("viaSpec", "notStarted", "", ["highIdea"]),
      specification("repoASpec", "building", "/srv/repoA/", ["lowIdea"]),
      specification("ownRepoSpec", "building", ""),
      specification("landedSpec", "landedPlan", ""),
    ],
    point: [point("closedPoint", "closed", ["building"]), point("openPoint", "open", ["building"])],
    feedback: [feedback("note", ["building"])],
  },
  [
    graphNode("wave", "mergedWave", ["repoASpec"], { state: "merged" }),
    graphNode("wave", "buildingWave", ["repoASpec"], { state: "building" }),
    graphNode("wave", "queuedWave", ["repoASpec"], { state: "queued" }),
    graphNode("task", "waveTask", ["mergedWave"], { state: "running" }),
    graphNode("task", "fastTask", ["highIdea"], { state: "done" }),
    graphNode("mystery", "unknownKind", ["highIdea"]),
    graphNode("plan", "planWithoutItem", []),
  ],
  {
    landedIdeaOld: "landed", landedIdeaNew: "landed", landedPlan: "landed", landedSpec: "landed",
    answeredQuestion: "answered", building: "building",
  },
  ["withoutNode"],
)

const sections = brainstormOverview(FIXTURE)
const cards = sections.flatMap((section) => section.cards)
const card = (id: string): OverviewCard => {
  const found = cards.find((candidate) => candidate.id === id)
  if (found === undefined) throw new Error(`no card ${id}`)
  return found
}
const ideaCard = (id: string) => card(id) as IdeaCard
const planCard = (id: string) => card(id) as PlanCard
const sectionOf = (id: string) => sections.find((section) => section.cards.some((candidate) => candidate.id === id))?.key

describe("sections", () => {
  it.each([
    { id: "parkedWithQuestion", section: "parked", dot: "notYet" },
    { id: "waitingIdea", section: "needsYou", dot: "needsYou" },
    { id: "notStarted", section: "needsYou", dot: "needsYou" },
    { id: "unapproved", section: "needsYou", dot: "needsYou" },
    { id: "landedPlan", section: "landed", dot: "done" },
    { id: "landedIdeaNew", section: "landed", dot: "done" },
    { id: "building", section: "building", dot: "working" },
    { id: "highIdea", section: "ideas", dot: "notYet" },
  ])("$id goes to $section", ({ id, section, dot }) => {
    expect(sectionOf(id)).toBe(section)
    expect(card(id).dot).toBe(dot)
  })

  it("lists every idea and plan with both log item and node exactly once, only non-empty sections", () => {
    const ids = cards.map((candidate) => candidate.id)
    const expected = [...FIXTURE.logs.idea.items, ...FIXTURE.logs.plan.items].map((item) => item.id).filter((id) => id !== "withoutNode")
    expect([...ids].sort()).toEqual([...expected].sort())
    expect(sections.map((section) => section.key)).toEqual(["needsYou", "building", "ideas", "landed", "parked"])
    expect(sections.map((section) => section.isOpenAtFirst)).toEqual([true, true, true, false, false])
    expect(brainstormOverview(brainstormOf({ idea: [idea("only")] })).map((section) => section.key)).toEqual(["ideas"])
  })

  it("orders by priority, landed plans first then ideas by at descending", () => {
    const idsOf = (key: string) => sections.find((section) => section.key === key)?.cards.map((candidate) => candidate.id)
    expect(idsOf("ideas")).toEqual(["highIdea", "lowIdea"])
    expect(idsOf("landed")).toEqual(["landedPlan", "landedIdeaNew", "landedIdeaOld"])
  })
})

describe("relations", () => {
  it("links a plan to an idea it reaches only through a specification", () => {
    expect(planCard("notStarted").ideas).toEqual([{ id: "highIdea", title: "highIdea", dot: "notYet" }])
    expect(ideaCard("highIdea").plans).toEqual([{ id: "notStarted", title: "notStarted", dot: "needsYou" }])
  })

  it("splits questions into open and answered, keeps answers and factory decisions out of the idea's decisions", () => {
    const high = ideaCard("highIdea")
    expect(high.openQuestions).toEqual([])
    expect(high.answeredQuestions.map((line) => [line.question.id, line.answers.map((answer) => answer.id)]))
      .toEqual([["answeredQuestion", ["answer"]]])
    expect(high.decisions.map((item) => item.id)).toEqual(["ownerDecision"])
    expect(ideaCard("waitingIdea").openQuestions.map((line) => line.question.id)).toEqual(["openQuestion"])
  })

  it("counts factory-authored decisions, points open first, feedback and cost on the plan", () => {
    const building = planCard("building")
    expect(building.factoryDecisions.map((item) => item.id)).toEqual(["orchestratorDecision"])
    expect(building.points.map((item) => item.id)).toEqual(["openPoint", "closedPoint"])
    expect(building.feedback.map((item) => item.id)).toEqual(["note"])
    expect(building.isApproved && building.hasStarted).toBe(true)
  })

  it("takes a plan's cost from its own node", () => {
    const withCost = brainstormOf({ plan: [plan("costly")] })
    withCost.graph.nodes[0].cost = 1.5
    expect(brainstormOverview(withCost).flatMap((section) => section.cards).map((item) => (item as PlanCard).cost)).toEqual([1.5])
  })

  it("lists fast-lane tasks on the idea only", () => {
    expect(ideaCard("highIdea").tasks).toEqual([{ id: "fastTask", title: "fastTask", dot: "done" }])
  })
})

describe("specification lines", () => {
  it.each([
    { id: "repoASpec", plan: "building", repo: "repoA", dot: "working", stage: "building", detailStore: "repoA/building" },
    { id: "ownRepoSpec", plan: "building", repo: "gigachad-bot", dot: "notYet", stage: "waiting", detailStore: "other/building" },
    { id: "viaSpec", plan: "notStarted", repo: "gigachad-bot", dot: "notYet", stage: "", detailStore: null },
    { id: "landedSpec", plan: "landedPlan", repo: "gigachad-bot", dot: "done", stage: "waiting", detailStore: "gigachad-bot/landedPlan" },
  ])("$id", ({ id, plan: planId, ...expected }) => {
    const line = planCard(planId).specifications.find((candidate) => candidate.specification.id === id)
    expect(line && { repo: line.repo, dot: line.dot, stage: line.stage, detailStore: line.detailStore }).toEqual(expected)
  })

  it("counts landed specifications and marks a plan blocked by a blocked wave", () => {
    expect(planCard("landedPlan").landedCount).toBe(1)
    const blocked = brainstormOf(
      { plan: [plan("p", { factory_plans: ["x/p"] })], specification: [specification("s", "p", "")] },
      [graphNode("wave", "w", ["s"], { state: "blocked" }), graphNode("wave", "m", ["s"], { state: "merged" })],
    )
    const [line] = (brainstormOverview(blocked)[0].cards[0] as PlanCard).specifications
    expect([line.dot, line.stage]).toEqual(["blocked", "blocked"])
    expect(brainstormOverview(blocked)[0].cards[0].dot).toBe("blocked")
  })
})

it("ignores unknown node kinds, dangling ids and items or nodes without their counterpart", () => {
  expect(cards.some((candidate) => ["withoutNode", "planWithoutItem", "unknownKind"].includes(candidate.id))).toBe(false)
  const allQuestionIds = cards.flatMap((candidate) => [...candidate.openQuestions, ...candidate.answeredQuestions]).map((line) => line.question.id)
  expect(allQuestionIds).not.toContain("danglingQuestion")
})

describe("question ideaIds", () => {
  const reaching = brainstormOf(
    {
      idea: [idea("farIdea"), idea("viaIdea", { from: ["farIdea"] }), idea("directIdea"), idea("decidedIdea"), idea("specIdea")],
      question: [
        question("cardQuestion", ["directIdea", "decision", "spec", "viaIdea", "planBeyond"]),
        question("chainQuestion", ["specIdea"]),
      ],
      decision: [decision("decision", ["decidedIdea"])],
      plan: [plan("planBeyond", { from: ["farIdea"] }), plan("chainPlan", { from: ["chainQuestion"], factory_plans: ["x/chainPlan"] })],
      specification: [specification("spec", "other", "", ["specIdea"])],
    },
  )
  const reachingCards = brainstormOverview(reaching).flatMap((section) => section.cards)
  const reachingCard = (id: string) => reachingCards.find((candidate) => candidate.id === id) as OverviewCard
  const directIdeas = ["viaIdea", "directIdea", "decidedIdea", "specIdea"]

  it("lists the ideas reached directly or through a decision or specification, in log order, none beyond an idea or plan", () => {
    expect(reachingCard("directIdea").openQuestions.map((line) => line.ideaIds)).toEqual([directIdeas])
    expect(reachingCard("planBeyond").openQuestions.map((line) => line.ideaIds)).toEqual([directIdeas])
  })

  it("carries them on a chain question", () => {
    const chainLines = (reachingCard("chainPlan") as PlanCard).chain.flatMap((group) => group.questions)
    expect(chainLines.map((line) => [line.question.id, line.ideaIds])).toEqual([["chainQuestion", ["specIdea"]]])
  })
})

describe("chain", () => {
  const chained = brainstormOf(
    {
      idea: [idea("parentIdea", { from: ["childIdea", "rootQuestion"] }), idea("childIdea", { from: ["parentIdea"] })],
      question: [question("rootQuestion", []), question("childQuestion", ["childIdea"])],
      decision: [
        decision("childAnswer", ["childQuestion"]),
        decision("laterAnswer", ["childQuestion"]),
        decision("specDecision", ["otherSpec"]),
        decision("orphanDecision", ["ghost"]),
        decision("factoryDecision", ["chainedPlan"], "orchestrator"),
      ],
      plan: [plan("chainedPlan", { from: ["childAnswer", "orphanDecision"], factory_plans: ["x/chainedPlan"] }), plan("otherPlan")],
      specification: [specification("otherSpec", "otherPlan", "", ["childIdea"]), specification("ownSpec", "chainedPlan", "", ["specDecision"])],
    },
    [graphNode("mystery", "unknownKind", ["childIdea"])],
  )
  const chainedPlan = brainstormOverview(chained).flatMap((section) => section.cards).find((item) => item.id === "chainedPlan") as PlanCard
  const groups = chainedPlan.chain.map((group) => ({
    idea: group.idea?.id ?? null,
    questions: group.questions.map((line) => [line.question.id, line.answers.map((answer) => answer.id)]),
    decisions: group.decisions.map((item) => item.id),
    specifications: group.specifications.map((item) => item.id),
  }))

  it.each([
    { idea: "parentIdea", questions: [], decisions: [], specifications: [] },
    {
      idea: "childIdea", questions: [["childQuestion", ["childAnswer", "laterAnswer"]]], decisions: ["specDecision"], specifications: ["otherSpec"],
    },
    { idea: null, questions: [["rootQuestion", []]], decisions: ["orphanDecision"], specifications: [] },
  ])("files the records of $idea under it", (expected) => {
    expect(groups.find((group) => group.idea === expected.idea)).toEqual(expected)
  })

  it("lists each chain record once, ideas in log order, null group last, factory decisions and own specifications absent", () => {
    expect(groups.map((group) => group.idea)).toEqual(["parentIdea", "childIdea", null])
    const filedIds = groups.flatMap((group) => [...group.questions.map(([id]) => id), ...group.decisions, ...group.specifications])
    expect(new Set(filedIds).size).toBe(filedIds.length)
    expect(filedIds).not.toContain("factoryDecision")
    expect(filedIds).not.toContain("ownSpec")
  })

  it("leaves the null group out when every record reaches an idea", () => {
    const simple = brainstormOf({ idea: [idea("i")], plan: [plan("p", { from: ["i"] })] })
    const simplePlan = brainstormOverview(simple).flatMap((section) => section.cards).find((item) => item.id === "p") as PlanCard
    expect(simplePlan.chain.map((group) => group.idea?.id ?? null)).toEqual(["i"])
  })
})
