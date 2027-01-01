// @vitest-environment node
// Tests of the document behind a card: what it gathers and its headings.
import { describe, expect, it } from "vitest"
import { brainstormOverview } from "../brainstormOverview"
import {
  documentHeadings, documentOf, type IdeaDocument, type PlanDocument,
} from "../brainstormDocument"
import { brainstormOf, decision, graphNode, idea, plan, point, question, specification } from "./brainstormBuilders"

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
      decision("factoryDecision", ["mainPlan"], { by: "orchestrator" }),
    ],
    plan: [
      plan("basePlan", { factory_plans: ["app/basePlan"] }),
      plan("mainPlan", { factory_plans: ["app/mainPlan"], from: ["baseSpec", "chainOpen"] }),
    ],
    specification: [
      specification("baseSpec", "basePlan", { from: ["rootIdea"] }),
      specification("mainSpec", "mainPlan", { from: ["ideaDecision", "chainAnswer"] }),
      specification("emptySpec", "mainPlan"),
    ],
    point: [point("mainPoint", "open", ["mainPlan"])],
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
    const waves = MAIN.card.specifications.map((line) => line.waves)
    expect(waves).toEqual([
      [{ id: "mainWave", taskIds: ["doneTask", "pendingTask"] }],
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
  it.each([
    ["a plan", "mainPlan", ["Comes from", "Questions", "Decisions", "Builds on", "Points"]],
    ["an idea with questions and plans", "rootIdea", ["Open questions", "Answered questions", "Decisions", "Plans"]],
    ["an idea with only text", "textOnlyIdea", []],
  ])("lists the non-empty sections of %s", (_case, id, expected) => {
    expect(documentHeadings(documentById(id)).map(({ title }) => title)).toEqual(expected)
  })

  it("lists no text field of a specification whose texts are not loaded", () => {
    const [line] = (documentById("mainPlan") as PlanDocument).card.specifications
    const withoutTexts = { ...line.specification, today: undefined, requirements: undefined, constraints: undefined }
    expect(specificationHeadings({ ...line, specification: withoutTexts }).map(({ title }) => title)).toEqual(["Work"])
  })

  it.each([
    ["with waves", "mainSpec", ["Work", "What must hold", "Today", "Limits"]],
    ["without waves", "emptySpec", ["What must hold", "Today", "Limits"]],
  ])("lists what a specification %s shows", (_case, id, expected) => {
    const { specifications } = (documentById("mainPlan") as PlanDocument).card
    expect(specificationHeadings(specifications.find(({ specification }) => specification.id === id)!).map(({ title }) => title)).toEqual(expected)
  })
})
