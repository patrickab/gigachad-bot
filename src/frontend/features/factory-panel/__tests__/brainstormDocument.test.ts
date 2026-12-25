// @vitest-environment node
// Tests of the document model a brainstorm card opens into.
import type { BrainstormRecordName, GraphNodeKind } from "agent-factory/answers"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { describe, expect, it } from "vitest"
import { narrowBrainstorm, type Brainstorm, type BrainstormGraphNode, type BrainstormItem } from "@/lib/domain/brainstorm"
import { brainstormOverview } from "../brainstormOverview"
import {
  documentHeadings, documentOf, OVERVIEW_TAB, resolvedTab, type IdeaDocument, type PlanDocument,
} from "../brainstormDocument"

// Every fixture is an element of the published `brainstorm.get` sample with only the fields its case is about overridden.
const SAMPLE = narrowBrainstorm(ANSWER_SAMPLES["brainstorm.get"])
const sampleItem = <R extends BrainstormRecordName>(record: R): BrainstormItem<R> => {
  const [item] = SAMPLE.logs[record].items
  if (item === undefined) throw new Error(`the sample has no ${record} item`)
  return item
}
const { seq, at, by } = sampleItem("idea")
const META = { seq, at, by }

const idea = (id: string): BrainstormItem<"idea"> =>
  ({ ...sampleItem("idea"), id, title: id, priority: 0, parked: "no", from: [] })
const question = (id: string, from: string[]): BrainstormItem<"question"> => ({ ...sampleItem("question"), id, title: id, from })
const decision = (id: string, from: string[], author = "user"): BrainstormItem<"decision"> =>
  ({ ...sampleItem("decision"), id, by: author, title: id, priority: 0, from })
const plan = (id: string, from: string[] = []): BrainstormItem<"plan"> =>
  ({ ...sampleItem("plan"), id, plan_name: id, approved: "yes", factory_plans: [`app/${id}`], priority: 0, from })
const specification = (id: string, planName: string, from: string[] = []): BrainstormItem<"specification"> =>
  ({ ...sampleItem("specification"), id, plan_name: planName, title: id, repo: "", priority: 0, from })
const point = (id: string, from: string[]): BrainstormItem<"point"> =>
  ({ ...META, id, key: id, kind: "minor", state: "open", text: "", file: "", line: 0, waveId: "", wave: "", task: "", why: "", from })

const graphNode = (kind: string, id: string, from: string[], fields: Partial<BrainstormGraphNode> = {}): BrainstormGraphNode => ({
  ...SAMPLE.graph.nodes[0], kind: kind as GraphNodeKind, id, title: id, state: null, cost: 0, from, status: "open",
  needsOwner: false, ...fields,
})

type AnyItem = BrainstormItem<BrainstormRecordName>
const RECORDS = Object.keys(SAMPLE.logs) as BrainstormRecordName[]

/** The sample with these logs, one record node per item, plus `extraNodes`. */
function brainstormOf(items: Partial<Record<BrainstormRecordName, AnyItem[]>>, extraNodes: BrainstormGraphNode[] = []): Brainstorm {
  const logs = Object.fromEntries(RECORDS.map((record) => [record, { seq: 1, items: items[record] ?? [] }])) as Brainstorm["logs"]
  const recordNodes = RECORDS.flatMap((record) => (items[record] ?? []).map((item) => graphNode(record, item.id, item.from ?? [])))
  return { ...SAMPLE, repo: "/home/me/git/app", logs, graph: { nodes: [...recordNodes, ...extraNodes], roots: [] } }
}

// basePlan's specification comes from rootIdea; mainPlan's chain reaches it, rootIdea's questions and a decision upward.
const FIXTURE = brainstormOf(
  {
    idea: [idea("rootIdea"), idea("textOnlyIdea")],
    question: [
      question("chainAnswered", ["rootIdea"]),
      question("chainOpen", ["rootIdea"]),
      question("ownOpen", ["mainPlan"]),
    ],
    decision: [
      decision("chainAnswer", ["chainAnswered"]),
      decision("ideaDecision", ["rootIdea"]),
      decision("factoryDecision", ["mainPlan"], "orchestrator"),
    ],
    plan: [plan("basePlan"), plan("mainPlan", ["baseSpec", "chainOpen"])],
    specification: [
      specification("baseSpec", "basePlan", ["rootIdea"]),
      specification("mainSpec", "mainPlan", ["ideaDecision", "chainAnswer"]),
      specification("emptySpec", "mainPlan"),
    ],
    point: [point("mainPoint", ["mainPlan"])],
  },
  [
    graphNode("wave", "mainWave", ["mainSpec"], { state: "building" }),
    graphNode("task", "doneTask", ["mainWave"], { state: "done" }),
    graphNode("task", "pendingTask", ["mainWave"], { state: "pending" }),
  ],
)
const SECTIONS = brainstormOverview(FIXTURE)
const documentById = (id: string) => {
  const document = documentOf(SECTIONS, id)
  if (document === null) throw new Error(`no document for ${id}`)
  return document
}
const MAIN = documentById("mainPlan") as PlanDocument
const ROOT_IDEA = documentById("rootIdea") as IdeaDocument

describe("documentOf", () => {
  it("returns null for an id no section holds", () => {
    expect(documentOf(SECTIONS, "ghost")).toBeNull()
  })

  it("groups a plan's own and chain questions, open first, each once, with their answers", () => {
    expect(MAIN.questions.map((line) => [line.question.id, line.answers.map((answer) => answer.id)])).toEqual([
      ["ownOpen", []], ["chainOpen", []], ["chainAnswered", ["chainAnswer"]],
    ])
  })

  it("lists chain decisions, then factory decisions, each once", () => {
    expect(MAIN.decisions.map((item) => item.id)).toEqual(["ideaDecision", "factoryDecision"])
  })

  it("lists built-on specifications with their plan's id", () => {
    expect(MAIN.builtOn.map((line) => [line.specification.id, line.planId])).toEqual([["baseSpec", "basePlan"]])
  })

  it("carries each specification line's waves with their tasks", () => {
    const waves = MAIN.card.specifications.map((line) => line.waves.map((wave) => ({
      id: wave.id, dot: wave.dot, stage: wave.stage, tasks: wave.tasks.map((task) => [task.id, task.dot]),
    })))
    expect(waves).toEqual([
      [{ id: "mainWave", dot: "working", stage: "building", tasks: [["doneTask", "done"], ["pendingTask", "notYet"]] }],
      [],
    ])
  })

  it("makes an idea's document its card", () => {
    const card = SECTIONS.flatMap((section) => section.cards).find((candidate) => candidate.id === "rootIdea")
    expect(ROOT_IDEA).toEqual({ kind: "idea", card })
  })

  it("shows one decision reaching an idea and a plan as the same item in both", () => {
    const inIdea = ROOT_IDEA.card.decisions.find((item) => item.id === "ideaDecision")
    const inPlan = MAIN.decisions.find((item) => item.id === "ideaDecision")
    expect(inIdea).toBeDefined()
    expect(inPlan).toBe(inIdea)
  })
})

describe("resolvedTab", () => {
  it.each([
    ["a specification of the plan", "mainSpec", "mainSpec"],
    ["another plan's specification", "baseSpec", OVERVIEW_TAB],
    ["an unknown tab", "ghost", OVERVIEW_TAB],
  ])("resolves %s", (_case, tab, expected) => {
    expect(resolvedTab(MAIN, tab)).toBe(expected)
  })

  it("gives an idea only the overview tab", () => {
    expect(resolvedTab(ROOT_IDEA, "mainSpec")).toBe(OVERVIEW_TAB)
  })
})

describe("documentHeadings", () => {
  const titlesOf = (id: string, tab: string) => documentHeadings(documentById(id), tab).map((heading) => heading.title)

  it.each([
    ["a plan's overview", "mainPlan", OVERVIEW_TAB,
      ["Comes from", "Questions", "Decisions", "Builds on", "Points", "Specifications"]],
    ["a specification with waves", "mainPlan", "mainSpec", ["Work", "Today", "What must hold", "Limits"]],
    ["a specification without waves", "mainPlan", "emptySpec", ["Today", "What must hold", "Limits"]],
    ["an idea with questions and plans", "rootIdea", OVERVIEW_TAB,
      ["Open questions", "Answered questions", "Decisions", "Plans"]],
    ["an idea with only text", "textOnlyIdea", OVERVIEW_TAB, []],
  ])("lists the non-empty sections of %s", (_case, id, tab, expected) => {
    expect(titlesOf(id, tab)).toEqual(expected)
  })
})
