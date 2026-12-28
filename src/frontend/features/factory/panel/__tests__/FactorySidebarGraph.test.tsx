// Tests of the pages that draw the plan graph, and of what they and the factory's sidebar hand to them.
import { useMemo, useState, type ReactElement } from "react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { narrowBrainstorm, type Brainstorm, type BrainstormRef } from "@/lib/domain/brainstorm"
import type { Ask } from "@/lib/domain/decisions"
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import type { NodeFacts } from "../planGraph/planGraphModel"
import type { UnloadedPlans } from "../UnloadedPlan"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), listDecided: vi.fn(async () => []), listOpenAsks: vi.fn(async (): Promise<Ask[]> => []), updateUserSettings: vi.fn(async () => ({})), ApiError }
})

vi.mock("@/lib/client/api", () => api)
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))
const drawing = vi.hoisted(() => ({ layoutCount: 0 }))
// React Flow lays nothing out in jsdom
vi.mock("../planGraph/PlanGraphSurface", () => ({
  PlanGraphSurface: function FakeSurface({ work, shownPlanIds, factsById, unloadedPlans, selectedId, onSelect }: {
    work: WorkGraph; shownPlanIds: ReadonlySet<string>; factsById: ReadonlyMap<string, NodeFacts>; unloadedPlans: UnloadedPlans | null
    selectedId: string | null; onSelect: (id: string) => void
  }) {
    useMemo(() => { drawing.layoutCount += 1 }, [work, shownPlanIds, factsById, unloadedPlans?.settledById]) // eslint-disable-line react-hooks/exhaustive-deps
    return <div role="group" aria-label="Plan graph">
      <output aria-label="Selected node">{selectedId}</output>
      <ul aria-label="Decisions by node">
        {work.nodes.flatMap(({ id }) => (factsById.get(id)?.decisions ?? []).map((item) => <li key={`${id} ${item.id}`}>{`${id} ${item.id}`}</li>))}
      </ul>
      {work.nodes.filter((node) => shownPlanIds.has(node.id)).map((node) => (
        <button key={node.id} type="button" onClick={() => onSelect(node.id)}>{node.title}</button>
      ))}
    </div>
  },
}))

import type { DocumentTarget, DocumentView } from "../brainstormDocument"
import { FactoryGraphPage } from "../FactoryGraphPage"
import { FactoryItemPage } from "../FactoryItemPage"
import { FactorySidebar } from "../FactorySidebar"

/** The page of "my-plan", first with the plan at work. */
function PlanPage() {
  const [view, setView] = useState<DocumentView>("work")
  return <FactoryItemPage onSelectTab={() => {}} view={view} onSelectView={setView} brainstormRef={REF} origin="mine" itemId="my-plan" onOpenItem={() => {}} onShowDecision={() => {}} />
}

/** The graph of all plans and beside it the page of what was opened in it. */
function AllPlans() {
  const [itemId, setItemId] = useState<string | null>(null)
  const open = ({ documentId }: { documentId: string }) => setItemId(documentId)
  return <>
    <FactoryGraphPage brainstormRef={REF} origin="mine" ownIds={["mine"]} onOpenItem={open} />
    {itemId && <section aria-label="Page"><FactoryItemPage onSelectTab={() => {}} key={itemId} brainstormRef={REF} origin="mine" itemId={itemId} onOpenItem={open} onShowDecision={() => {}} /></section>}
  </>
}

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }
const SAMPLE = narrowBrainstorm(ANSWER_SAMPLES["brainstorm.get"])
const [SAMPLE_PLAN] = SAMPLE.logs.plan.items
const EMPTY_LOG = { seq: 0, items: [] }

const planItem = (id: string, seq: number, sessions: string[]) =>
  ({ ...SAMPLE_PLAN, id, seq, plan_name: id, approved: "no" as const, architect: "no" as const, factory_plans: [], from: [], sessions })
const planWork = (id: string): WorkNode =>
  ({ kind: "plan", id, title: id, state: "draft", why: null, progress: null, parent: null, after: [], actions: ["approve", "edit_links"] })

const WITHOUT_WORK: Brainstorm = {
  ...SAMPLE, ...REF, work: undefined,
  logs: {
    ...SAMPLE.logs, idea: EMPTY_LOG, question: EMPTY_LOG, decision: EMPTY_LOG, specification: EMPTY_LOG,
    plan: { seq: 8, items: [planItem("my-plan", 7, ["mine"]), planItem("other-plan", 8, ["other"])] },
  },
  graph: {
    nodes: ["my-plan", "other-plan"].map((id) => ({ ...SAMPLE.graph.nodes[0], kind: "plan", id, title: id, state: null, status: "planned", from: [], missing: [] })),
    roots: ["my-plan", "other-plan"],
  },
}
const WITH_WORK: Brainstorm = { ...WITHOUT_WORK, work: { nodes: [planWork("my-plan"), planWork("other-plan")] } }

let storedEntries: Map<string, string>

beforeEach(() => {
  storedEntries = new Map()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storedEntries.get(key) ?? null,
    setItem: (key: string, value: string) => { storedEntries.set(key, value) },
    removeItem: (key: string) => { storedEntries.delete(key) },
  })
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
})
afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
  api.listOpenAsks.mockReset().mockResolvedValue([])
  vi.unstubAllGlobals()
})

const renderPlans = (answer: Brainstorm, view: ReactElement) => {
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return answer
    if (action === "brainstorm.call") return {}
    throw new api.ApiError("unknown", 404, "not_found")
  })
  render(view)
}
const planNames = async () => within(await findGraph()).getAllByRole("button").map((button) => button.textContent)
const findGraph = () => screen.findByRole("group", { name: "Plan graph" })
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
const page = () => within(screen.getByRole("region", { name: "Page" }))
const pressCard = async (name: string) => fireEvent.click(within(await findGraph()).getByRole("button", { name }))
const approve = () => fireEvent.click(page().getAllByRole("button", { name: "Approve" })[0])
const sentEdits = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.call").map(([, params]) => params)

it("shows a plan's graph first; the switch leads to its tree and is remembered", async () => {
  renderPlans(WITH_WORK, <PlanPage />)
  await findGraph()

  press("Tree")
  expect(screen.queryByRole("group", { name: "Plan graph" })).toBeNull()
  cleanup()

  renderPlans(WITH_WORK, <PlanPage />)
  expect(await screen.findByRole("button", { name: "Tree" })).toHaveAttribute("aria-pressed", "true")
  expect(screen.queryByRole("group", { name: "Plan graph" })).toBeNull()
})

it("opens a started plan's card at work and another plan's at its details", async () => {
  const opened: DocumentTarget[] = []
  const started = { ...planItem("my-plan", 7, ["mine"]), approved: "yes" as const, factory_plans: ["factory-plan"] }
  renderPlans({ ...WITH_WORK, logs: { ...WITH_WORK.logs, plan: { seq: 8, items: [started, planItem("other-plan", 8, ["mine"])] } } },
    <FactorySidebar brainstormRef={REF} hasBrainstorm origin="mine" isShown onOpenItem={(target) => opened.push(target)} selectedId={null} />)
  fireEvent.click(await screen.findByRole("button", { name: "my-plan" }))
  press("other-plan")
  expect(opened.map(({ documentId, view }) => [documentId, view])).toEqual([["my-plan", "work"], ["other-plan", "details"]])
})

it("says why the page of all plans is empty for an answer without `work`", async () => {
  renderPlans(WITHOUT_WORK, <AllPlans />)
  expect(await screen.findByText(/too old to draw/)).toBeInTheDocument()
})

it("draws a plan together with the plans it or its waves are linked to", async () => {
  renderPlans({ ...WITH_WORK, work: { nodes: [
    planWork("my-plan"), planWork("other-plan"), planWork("unlinked-plan"),
    { ...planWork("wave-1"), kind: "wave", parent: "other-plan", after: [{ id: "my-plan", fulfilled: false, reason: "" }] },
  ] } }, <PlanPage />)
  expect(await planNames()).toEqual(["my-plan", "other-plan"])
})

it("points the graph to a specification's latest wave, and the tree to a wave's specification", async () => {
  const [specification] = SAMPLE.logs.specification.items
  const [graphNode] = SAMPLE.graph.nodes
  const wave = (id: string) => ({ ...graphNode, kind: "wave" as const, id, title: id, from: ["specification"], missing: [] })
  const answer: Brainstorm = {
    ...WITH_WORK,
    logs: { ...WITH_WORK.logs, specification: { seq: 1, items: [{ ...specification, id: "specification", plan_name: "my-plan", from: ["my-plan"] }] } },
    graph: { ...WITH_WORK.graph, nodes: [
      ...WITH_WORK.graph.nodes,
      { ...graphNode, kind: "specification", id: "specification", from: ["my-plan"], missing: [] }, wave("wave-1"), wave("wave-2"),
    ] },
    work: { nodes: [planWork("my-plan"), ...["wave-1", "wave-2"].map((id): WorkNode => ({ ...planWork(id), kind: "wave", parent: "my-plan" }))] },
  }
  const pageOf = (itemId: string, tab?: string) =>
    <FactoryItemPage onSelectTab={() => {}} view="work" onSelectView={() => {}} brainstormRef={REF} origin="mine" itemId={itemId} tab={tab} onOpenItem={() => {}} onShowDecision={() => {}} />
  renderPlans(answer, pageOf("my-plan", "specification"))
  expect(await screen.findByRole("status", { name: "Selected node" })).toHaveTextContent("wave-2")
  cleanup()

  const broughtIntoSight: (string | undefined)[] = []
  Element.prototype.scrollIntoView = function (this: HTMLElement) { broughtIntoSight.push(this.dataset.part) }
  renderPlans(answer, pageOf("wave-1"))
  await findGraph()
  press("Tree")
  expect(broughtIntoSight).toEqual(["specification"])
})

it("shows the list and no graph for an answer without `work`", async () => {
  renderPlans(WITHOUT_WORK, <FactorySidebar brainstormRef={REF} hasBrainstorm origin="mine" isShown onOpenItem={() => {}} selectedId={null} />)
  await screen.findByRole("region", { name: "Planning" })
  expect(screen.getByRole("group", { name: "Plans of" })).toBeInTheDocument()
  cleanup()

  renderPlans(WITHOUT_WORK, <PlanPage />)
  const viewSwitch = await screen.findByRole("group", { name: "Show the plan as" })
  expect(within(viewSwitch).getAllByRole("button").map((button) => button.textContent)).toEqual(["Tree", "Details"])
  expect(screen.queryByRole("group", { name: "Plan graph" })).toBeNull()
})

it("draws only the session's plans in Local and every plan in Global", async () => {
  renderPlans(WITH_WORK, <AllPlans />)
  expect(await planNames()).toEqual(["my-plan"])

  press("Global")
  expect(await planNames()).toEqual(["my-plan", "other-plan"])
})

it("serves panel and graph with one read, and keeps the graph's layout through an answer with equal content", async () => {
  const [question] = SAMPLE.logs.question.items
  const answerWith = (approved: "yes" | "no") => structuredClone<Brainstorm>({
    ...WITH_WORK,
    settledPlans: {},
    logs: {
      ...WITH_WORK.logs,
      question: { seq: 1, items: [{ ...question, id: "open-question", from: ["my-plan"] }] },
      plan: { seq: 8, items: [{ ...planItem("my-plan", 7, ["mine"]), approved }] },
    },
    graph: {
      ...WITH_WORK.graph,
      nodes: [...WITH_WORK.graph.nodes, { ...SAMPLE.graph.nodes[0], kind: "question", id: "open-question", from: ["my-plan"], missing: [] }],
    },
  })
  const brainstormReads = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.get").length
  renderPlans(answerWith("no"), <>
    <FactorySidebar brainstormRef={REF} hasBrainstorm origin="mine" isShown onOpenItem={() => {}} selectedId={null} />
    <PlanPage />
  </>)
  await findGraph()
  await screen.findByRole("region", { name: "Planning" })
  expect(screen.getByRole("group", { name: "Show the plan as" })).toBeInTheDocument()
  expect(brainstormReads()).toBe(1)
  const layoutsBefore = drawing.layoutCount

  api.callFactory.mockImplementation(async (action: string) => (action === "brainstorm.get" ? answerWith("yes") : {}))
  fireEvent.click(screen.getAllByRole("button", { name: "Approve" })[0])
  await screen.findAllByRole("button", { name: "Withdraw approval" })
  expect(brainstormReads()).toBe(2)
  expect(drawing.layoutCount).toBe(layoutsBefore)
})

it("hands the graph each open decision at the node it belongs to", async () => {
  const ask = (id: string, asker: Ask["asker"]): Ask => ({
    id, at: "2026-01-01T00:00:00Z", question: "Which store?", problem: "", implications: "",
    options: [{ label: "Files", implications: "", recommended: true }], default: null, asker, answer: null, delivery: null, deliveryError: null,
  })
  api.listOpenAsks.mockResolvedValue([
    ask("of-wave", { wave: "wave-1" }), ask("of-task", { wave: "wave-1", task: "task-1" }),
    ask("of-session", { session: "mine" }), ask("of-unknown", { wave: "gone" }),
  ])
  const [question] = SAMPLE.logs.question.items
  const [specification] = SAMPLE.logs.specification.items
  const [graphNode] = SAMPLE.graph.nodes
  renderPlans({
    ...WITH_WORK,
    logs: {
      ...WITH_WORK.logs,
      question: { seq: 1, items: [{ ...question, id: "open-question", from: ["my-plan"] }] },
      specification: { seq: 1, items: [{ ...specification, id: "specification", plan_name: "my-plan", from: ["my-plan"] }] },
    },
    graph: {
      ...WITH_WORK.graph,
      nodes: [
        ...WITH_WORK.graph.nodes,
        { ...graphNode, kind: "question", id: "open-question", from: ["my-plan"], missing: [] },
        { ...graphNode, kind: "specification", id: "specification", from: ["my-plan"], missing: [] },
      ],
    },
    work: { nodes: [
      planWork("my-plan"), planWork("other-plan"),
      { ...planWork("wave-1"), kind: "wave", parent: "my-plan", state: "running" }, { ...planWork("task-1"), kind: "task", parent: "wave-1", state: "running" },
    ] },
  }, <AllPlans />)

  await waitFor(() => {
    const entries = within(screen.getByRole("list", { name: "Decisions by node" })).getAllByRole("listitem").map((entry) => entry.textContent)
    expect(entries).toEqual(["my-plan question:open-question", "my-plan plan:my-plan", "wave-1 ask:of-wave", "task-1 ask:of-task"])
  })
})

it("selects a card, then opens it as its page, where approving edits the plan's item", async () => {
  renderPlans(WITH_WORK, <AllPlans />)
  await pressCard("my-plan")
  expect(screen.queryByRole("region", { name: "Page" })).toBeNull()
  await pressCard("my-plan")
  approve()

  await waitFor(() => expect(sentEdits()).toEqual([
    { repo: REF.repo, record: "plan", op: "edit", id: "my-plan", based_on_seq: 7, data: { approved: "yes" } },
  ]))
})
