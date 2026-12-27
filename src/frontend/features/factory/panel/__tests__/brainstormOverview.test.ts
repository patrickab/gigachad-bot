// @vitest-environment node
// Tests of the brainstorm's overview model: its cards and sections from the factory's answer.
import type { BrainstormRecordName, GraphNodeKind, WorkAction } from "agent-factory/answers"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { describe, expect, it } from "vitest"
import {
  narrowBrainstorm, type Brainstorm, type BrainstormFields, type BrainstormGraphNode, type BrainstormItem, type BrainstormStatus, type EditableRecordKind,
} from "@/lib/domain/brainstorm"
import { brainstormOverview, type IdeaCard, type OverviewCard, type PlanCard } from "../brainstormOverview"

// Every fixture is an element of the published `brainstorm.get` sample with only the fields its case is about overridden.
const SAMPLE = narrowBrainstorm(ANSWER_SAMPLES["brainstorm.get"])
const sampleItem = <R extends BrainstormRecordName>(record: R): BrainstormItem<R> => {
  const [item] = SAMPLE.logs[record].items
  if (item === undefined) throw new Error(`the sample has no ${record} item`)
  return item
}
const SAMPLE_NODE = SAMPLE.graph.nodes[0]
// The sample's point and feedback logs are empty: their items carry the sample's meta and the fields the frontend reads.
const { seq, at, by } = sampleItem("idea")
const META = { seq, at, by }

const idea = (id: string, fields: Partial<BrainstormItem<"idea">> = {}): BrainstormItem<"idea"> =>
  ({ ...sampleItem("idea"), id, title: id, priority: 0, parked: "no", from: [], ...fields })
const question = (id: string, from: string[]): BrainstormItem<"question"> => ({ ...sampleItem("question"), id, title: id, from })
const decision = (id: string, from: string[], by = "user"): BrainstormItem<"decision"> =>
  ({ ...sampleItem("decision"), id, by, title: id, priority: 0, from })
const plan = (id: string, fields: Partial<BrainstormItem<"plan">> = {}): BrainstormItem<"plan"> =>
  ({ ...sampleItem("plan"), id, plan_name: id, approved: "yes", factory_plans: [], priority: 0, from: [], ...fields })
const specification = (id: string, planName: string, repo: string, from: string[] = []): BrainstormItem<"specification"> =>
  ({ ...sampleItem("specification"), id, plan_name: planName, title: id, repo, priority: 0, from })
const point = (id: string, state: BrainstormItem<"point">["state"], from: string[]): BrainstormItem<"point"> =>
  ({ ...META, id, key: id, kind: "minor", state, text: "", file: "", line: 0, waveId: "", wave: "", task: "", why: "", from })
const feedback = (id: string, from: string[]): BrainstormItem<"feedback"> =>
  ({ ...META, id, kind: "", what: "", cost: "", suggestion: "", task: "", wave: "", from })

const graphNode = (kind: string, id: string, from: string[], fields: Partial<BrainstormGraphNode> = {}): BrainstormGraphNode => ({
  ...SAMPLE_NODE, kind: kind as GraphNodeKind, id, title: id, state: null, cost: 0, from, status: "open", needsOwner: false, ...fields,
})

type AnyItem = BrainstormItem<BrainstormRecordName>
const RECORDS = Object.keys(SAMPLE.logs) as BrainstormRecordName[]

/** The sample with these logs and one record node per item (status from `statuses`) but those of `idsWithoutNode`, plus `extraNodes`. */
function brainstormOf(
  items: Partial<Record<BrainstormRecordName, AnyItem[]>>, extraNodes: BrainstormGraphNode[] = [], statuses: Record<string, BrainstormStatus> = {},
  idsWithoutNode: string[] = [],
): Brainstorm {
  const logs = Object.fromEntries(RECORDS.map((record) => [record, { seq: 1, items: items[record] ?? [] }])) as Brainstorm["logs"]
  const recordNodes = RECORDS.flatMap((record) =>
    (items[record] ?? [])
      .filter((item) => !idsWithoutNode.includes(item.id))
      .map((item) => graphNode(record, item.id, item.from ?? [], { status: statuses[item.id] ?? "open" })))
  return { ...SAMPLE, repo: "/home/me/git/gigachad-bot", logs, graph: { nodes: [...recordNodes, ...extraNodes], roots: [] } }
}

/** Every field the frontend reads per editable record; keyed by them so a field added to the narrowing must be named here. */
const READ_FIELDS: { [R in EditableRecordKind]: Record<keyof BrainstormFields[R], true> } = {
  idea: { title: true, text: true, priority: true, parked: true, from: true },
  question: { title: true, text: true, from: true },
  decision: { title: true, text: true, priority: true, from: true },
  plan: {
    plan_name: true, approved: true, architect: true, factory_plans: true, priority: true, from: true, after: true, parked: true,
  },
  specification: {
    plan_name: true, title: true, repo: true, today: true, requirements: true, constraints: true, priority: true, from: true,
  },
}

describe("the published brainstorm.get sample", () => {
  it.each(Object.entries(READ_FIELDS))("carries every field the frontend reads of a %s", (record, fields) => {
    expect(Object.keys(sampleItem(record as EditableRecordKind))).toEqual(expect.arrayContaining(Object.keys(fields)))
  })

  it("derives its overview: the plan awaiting approval, the answered idea, the building plan and its specification on its wave", () => {
    const sampleSections = brainstormOverview(SAMPLE)
    const sampleCards = sampleSections.flatMap((section) => section.cards)
    expect(sampleSections.map((section) => [section.key, section.cards.map((candidate) => candidate.id)]))
      .toEqual([["needsYou", ["plan-2"]], ["building", ["plan-1"]], ["ideas", ["idea-1"]]])
    const [ideaOfSample, planOfSample] = [sampleCards[2] as IdeaCard, sampleCards[1] as PlanCard]
    expect(ideaOfSample.answeredQuestions.map((line) => [line.question.id, line.answers.map((answer) => answer.id)]))
      .toEqual([["question-1", ["decision-1"]]])
    expect(planOfSample.ideas.map((reference) => reference.id)).toEqual(["idea-1"])
    expect(planOfSample.cost).toBe(9)
    const [line] = planOfSample.specifications
    expect({ id: line.specification.id, repo: line.repo, dot: line.dot, stage: line.stage, detailStore: line.detailStore })
      .toEqual({ id: "specification-1", repo: "app", dot: "working", stage: "building", detailStore: "agent-factory/waves" })
  })
})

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
      plan("parkedPlan", { approved: "no", parked: "yes" }),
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
    { id: "parkedPlan", section: "parked", dot: "notYet" },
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

describe("park offers", () => {
  it("offers a plan Park or Unpark only where its work node names it", () => {
    const workNode = (id: string, actions: WorkAction[]) =>
      ({ kind: "plan" as const, id, title: id, state: "draft" as const, why: null, progress: null, parent: null, after: [], actions })
    const offered = brainstormOverview({
      ...FIXTURE, work: { nodes: [workNode("unapproved", ["approve", "park"]), workNode("parkedPlan", ["unpark"]), workNode("building", [])] },
    }).flatMap((section) => section.cards).filter((candidate): candidate is PlanCard => candidate.kind === "plan")
    expect(Object.fromEntries(offered.map((candidate) => [candidate.id, candidate.parkAction])))
      .toEqual({ unapproved: "park", parkedPlan: "unpark", building: null, notStarted: null, landedPlan: null })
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
    expect(ideaCard("highIdea").tasks).toEqual([{ id: "fastTask", title: "fastTask", dot: "done", agents: [] }])
  })
})

describe("agent rows", () => {
  const agentNode = (handle: string, parentId: string, tier: string | null, cost: number | null) => {
    const [role] = handle.split(":")
    const tokens = cost === null ? null : { input: cost * 100, output: cost * 10 }
    const agent = { role, tier, model: null, thinking: null, cacheShare: null, handle } as BrainstormGraphNode["agent"]
    return graphNode("agent", handle, [parentId], { title: `${handle} name`, cost, tokens, agent })
  }
  const row = (handle: string, tier: string | null, cost: number | null) => ({
    handle, role: handle.split(":")[0], name: `${handle} name`, tier, cost,
    tokens: cost === null ? null : { input: cost * 100, output: cost * 10 },
  })
  const withAgents = brainstormOf(
    {
      idea: [idea("i")],
      plan: [plan("p", { factory_plans: ["repo/p"] }), plan("q")],
      specification: [specification("s", "p", "")],
    },
    [
      graphNode("task", "fast", ["i"], { state: "done" }),
      graphNode("wave", "w", ["s"], { state: "building" }),
      graphNode("task", "t", ["w"], { state: "running" }),
      agentNode("coder:fast", "fast", "small", 1),
      agentNode("architect:p", "p", "huge", 2),
      agentNode("orchestrator:w", "w", "big", null),
      agentNode("coder:t", "t", "unknown-tier", 3),
      agentNode("scout:t1", "t", null, 4),
      agentNode("architect:q", "q", "mini", 5),
    ],
  )
  const cardsWithAgents = brainstormOverview(withAgents).flatMap((section) => section.cards)
  const cardOf = (id: string) => cardsWithAgents.find((candidate) => candidate.id === id) as OverviewCard

  it.each([
    { id: "i", agents: [row("coder:fast", "small", 1)] },
    {
      id: "p",
      agents: [row("architect:p", "huge", 2), row("orchestrator:w", "big", null), row("coder:t", null, 3), row("scout:t1", null, 4)],
    },
    { id: "q", agents: [row("architect:q", "mini", 5)] },
  ])("gives card $id each agent below it with the graph's values, graph order", ({ id, agents }) => {
    expect(cardOf(id).agents).toEqual(agents)
  })

  it("gives a task line its own agents", () => {
    const [line] = (cardOf("p") as PlanCard).specifications
    expect(line.waves[0].tasks[0].agents).toEqual([row("coder:t", null, 3), row("scout:t1", null, 4)])
    expect((cardOf("i") as IdeaCard).tasks[0].agents).toEqual([row("coder:fast", "small", 1)])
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

describe("work in review or merging", () => {
  const planOf = (...states: string[]) => {
    const brainstorm = brainstormOf(
      { plan: [plan("p", { factory_plans: ["x/p"] })], specification: states.map((_, index) => specification(`s${index}`, "p", "")) },
      states.map((state, index) => graphNode("wave", `w${index}`, [`s${index}`], { state })),
    )
    const card = brainstormOverview(brainstorm).flatMap((section) => section.cards).find((candidate) => candidate.id === "p") as PlanCard
    return { dot: card.dot, lines: card.specifications.map((line) => line.dot), tree: card.tree.status, branches: card.tree.branches.map((branch) => branch.status) }
  }

  it.each(["reviewing", "merging"])("shows a %s wave as landing in the list and in the tree", (state) => {
    expect(planOf(state)).toEqual({ dot: "landing", lines: ["landing"], tree: "landing", branches: ["landing"] })
  })

  it("shows a plan as building while any of its waves still builds, and as blocked before both", () => {
    expect(planOf("reviewing", "building")).toMatchObject({ dot: "working", tree: "running" })
    expect(planOf("reviewing", "building", "blocked")).toMatchObject({ dot: "blocked", tree: "blocked" })
  })

  it("takes the more severe of two waves of one specification", () => {
    const brainstorm = brainstormOf(
      { plan: [plan("p", { factory_plans: ["x/p"] })], specification: [specification("s", "p", "")] },
      [graphNode("wave", "a", ["s"], { state: "building" }), graphNode("wave", "b", ["s"], { state: "reviewing" })],
    )
    const card = brainstormOverview(brainstorm).flatMap((section) => section.cards).find((candidate) => candidate.id === "p") as PlanCard
    expect(card.specifications[0].dot).toBe("working")
  })
})

describe("a cancelled plan", () => {
  const withCancelled = brainstormOf(
    {
      idea: [idea("doneIdea", { from: [] })],
      plan: [
        plan("landedPlan", { from: ["doneIdea"], factory_plans: ["x/landedPlan"] }),
        plan("cancelledPlan", { from: ["doneIdea"], factory_plans: ["x/cancelledPlan"] }),
      ],
      question: [question("openOnCancelled", ["cancelledPlan"])],
      specification: [specification("cancelledSpec", "cancelledPlan", "")],
    },
    [graphNode("wave", "cancelledWave", ["cancelledSpec"], { state: "cancelled" })],
    { doneIdea: "landed", landedPlan: "landed", cancelledPlan: "cancelled", cancelledSpec: "cancelled" },
  )
  const overview = brainstormOverview(withCancelled)
  const cancelledCards = overview.flatMap((section) => section.cards)
  const sectionOfCancelled = (id: string) => overview.find((section) => section.cards.some((candidate) => candidate.id === id))?.key
  const cancelledPlan = cancelledCards.find((candidate) => candidate.id === "cancelledPlan") as PlanCard

  it("is parked with the grey dot even with an open question, its specifications cancelled", () => {
    expect(sectionOfCancelled("cancelledPlan")).toBe("parked")
    expect([cancelledPlan.dot, cancelledPlan.isCancelled]).toEqual(["notYet", true])
    expect(cancelledPlan.specifications.map((line) => [line.dot, line.stage])).toEqual([["notYet", "cancelled"]])
  })

  it("leaves a landed idea with one landed and one cancelled plan in landed, its reference to the cancelled plan grey", () => {
    const doneIdea = cancelledCards.find((candidate) => candidate.id === "doneIdea") as IdeaCard
    expect(sectionOfCancelled("doneIdea")).toBe("landed")
    expect(doneIdea.plans.map((reference) => [reference.id, reference.dot])).toEqual([["landedPlan", "done"], ["cancelledPlan", "notYet"]])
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

describe("an ended plan that is not loaded", () => {
  const [START, MIDDLE, END] = ["2026-01-01T10:00:00.000Z", "2026-01-01T11:00:00.000Z", "2026-01-01T12:00:00.000Z"]
  const TOKENS = { input: 1, output: 2, cacheWrite: 3, cacheRead: 4 }
  const coder = {
    title: "", cost: 2, tokens: TOKENS, span: { start: MIDDLE, end: END },
    agent: { role: "coder", tier: "big", model: null, thinking: null, cacheShare: null, handle: "coder:t1" } as BrainstormGraphNode["agent"],
  }
  const partNodes = [
    graphNode("wave", "w", ["s"], { state: "merged", span: { start: START, end: MIDDLE } }),
    graphNode("task", "t1", ["w"], { state: "done" }),
    graphNode("task", "t2", ["w"], { state: "cancelled" }),
    graphNode("agent", "coder:t1", ["t1"], coder),
  ]
  /** A plan `p` with one specification, whole and with what hangs under the plan left out. */
  const wholeAndSlim = (status: "landed" | "cancelled") => {
    const records = { idea: [idea("i")], plan: [plan("p", { from: ["i"], factory_plans: ["x/p"] })], specification: [specification("s", "p", "")] }
    const points = { point: [point("open1", "open", ["p"]), point("closed1", "closed", ["p"])], feedback: [feedback("f", ["p"])] }
    const statuses = { p: status, s: status }
    const slim = brainstormOf(records, [], statuses)
    const settled = { key: "k", span: { start: START, end: END }, tasksDone: 1, tasksTotal: 2, openPoints: 1, tokens: TOKENS, cost: 2 }
    return { whole: brainstormOf({ ...records, ...points }, partNodes, statuses), slim: { ...slim, settledPlans: { p: settled } } }
  }
  const shownOf = (brainstorm: Brainstorm) => {
    const overview = brainstormOverview(brainstorm)
    const section = overview.find(({ cards }) => cards.some(({ id }) => id === "p"))!
    const { dot, landedCount, cost, isCancelled, tree, specifications } = section.cards.find(({ id }) => id === "p") as PlanCard
    return { section: section.key, dot, landedCount, cost, isCancelled, status: tree.status, summary: tree.summary, specificationDots: specifications.map((line) => line.dot) }
  }

  it.each(["landed", "cancelled"] as const)("has the section, dot, counts, cost and span of its loaded card when %s", (status) => {
    const { whole, slim } = wholeAndSlim(status)
    expect(shownOf(slim)).toEqual(shownOf(whole))
  })
})
