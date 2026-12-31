// Tests of the pages that draw the plan graph, and of what they and the factory's sidebar hand to them.
import { useMemo, useState, type ReactElement } from "react"
import { afterEach, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ApiError } from "@/lib/client"
import type { Brainstorm } from "@/lib/domain/brainstorm"
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import type { NodeFacts } from "../planGraph/planGraphModel"
import type { UnloadedPlans } from "../UnloadedPlan"

const api = vi.hoisted(() => ({ callFactory: vi.fn(), listDecided: vi.fn(async () => []), updateUserSettings: vi.fn(async () => ({})) }))

vi.mock("@/lib/client/api", async () => ({
  ...api,
  ApiError: (await vi.importActual<typeof import("@/lib/client/http/request")>("@/lib/client/http/request")).ApiError,
}))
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

import { OVERVIEW_TAB, type DocumentTarget, type DocumentView } from "../brainstormDocument"
import { FactoryGraphPage } from "../FactoryGraphPage"
import { FactoryItemPage } from "../FactoryItemPage"
import { FactorySidebar } from "../FactorySidebar"
import { brainstormOf, graphNode, plan, question, REF, specification } from "./brainstormBuilders"

/** The page of "my-plan", first with the plan at work. */
function PlanPage() {
  const [view, setView] = useState<DocumentView>("work")
  return <FactoryItemPage tab={OVERVIEW_TAB} onSelectTab={() => {}} view={view} onSelectView={setView} isShown discussion={null} brainstormRef={REF} origin="mine" itemId="my-plan" onOpenItem={() => {}} onShowDecision={() => {}} />
}

/** The graph of all plans and beside it the page of what was opened in it. */
function AllPlans() {
  const [itemId, setItemId] = useState<string | null>(null)
  const open = ({ documentId }: { documentId: string }) => setItemId(documentId)
  return <>
    <FactoryGraphPage brainstormRef={REF} origin="mine" ownIds={["mine"]} isShown onOpenItem={open} />
    {itemId && <section aria-label="Page"><FactoryItemPage key={itemId} tab={OVERVIEW_TAB} onSelectTab={() => {}} view="details" onSelectView={() => {}} isShown discussion={null} brainstormRef={REF} origin="mine" itemId={itemId} onOpenItem={open} onShowDecision={() => {}} /></section>}
  </>
}

const planItem = (id: string, seq: number, sessions: string[]) => plan(id, { seq, approved: "no", sessions })
const planWork = (id: string): WorkNode =>
  ({ kind: "plan", id, title: id, state: "draft", why: null, progress: null, parent: null, after: [], actions: ["approve", "edit_links"] })

const WITH_WORK: Brainstorm = {
  ...brainstormOf({ plan: [planItem("my-plan", 7, ["mine"]), planItem("other-plan", 8, ["other"])] }, [], { "my-plan": "planned", "other-plan": "planned" }),
  work: { nodes: [planWork("my-plan"), planWork("other-plan")] },
}

afterEach(() => {
  api.callFactory.mockReset()
})

const renderPlans = (answer: Brainstorm, view: ReactElement) => {
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return answer
    if (action === "brainstorm.call") return {}
    throw new ApiError("unknown", 404, "not_found")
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
    <FactorySidebar brainstormRef={REF} isFactorySession origin="mine" isShown onOpenItem={(target) => opened.push(target)} selectedId={null} revealDecisionId={null} onRevealed={() => {}} />)
  fireEvent.click(await screen.findByRole("button", { name: "my-plan" }))
  press("other-plan")
  expect(opened.map(({ documentId, view }) => [documentId, view])).toEqual([["my-plan", "work"], ["other-plan", "details"]])
})

it("draws a plan together with the plans it or its waves are linked to", async () => {
  renderPlans({ ...WITH_WORK, work: { nodes: [
    planWork("my-plan"), planWork("other-plan"), planWork("unlinked-plan"),
    { ...planWork("wave-1"), kind: "wave", parent: "other-plan", after: [{ id: "my-plan", fulfilled: false, reason: "" }] },
  ] } }, <PlanPage />)
  expect(await planNames()).toEqual(["my-plan", "other-plan"])
})

it("points the graph to a specification's latest wave, and the tree to a wave's specification", async () => {
  const wave = (id: string) => graphNode("wave", id, ["specification"])
  const answer: Brainstorm = {
    ...WITH_WORK,
    logs: { ...WITH_WORK.logs, specification: { seq: 1, items: [specification("specification", "my-plan", { from: ["my-plan"] })] } },
    graph: { ...WITH_WORK.graph, nodes: [
      ...WITH_WORK.graph.nodes,
      graphNode("specification", "specification", ["my-plan"]), wave("wave-1"), wave("wave-2"),
    ] },
    work: { nodes: [planWork("my-plan"), ...["wave-1", "wave-2"].map((id): WorkNode => ({ ...planWork(id), kind: "wave", parent: "my-plan" }))] },
  }
  const pageOf = (itemId: string, tab: string = OVERVIEW_TAB) =>
    <FactoryItemPage onSelectTab={() => {}} view="work" onSelectView={() => {}} isShown discussion={null} brainstormRef={REF} origin="mine" itemId={itemId} tab={tab} onOpenItem={() => {}} onShowDecision={() => {}} />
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

it("shows a decision of another session's plan among all plans, also when only the session's own show", async () => {
  const shownDecisions: (string | undefined)[] = []
  Element.prototype.scrollIntoView = function (this: HTMLElement) { shownDecisions.push(this.dataset.decisionId) }
  function Revealing() {
    const [decisionId, setDecisionId] = useState<string | null>("question:other-question")
    return <FactorySidebar brainstormRef={REF} isFactorySession origin="mine" isShown onOpenItem={() => {}} selectedId={null} revealDecisionId={decisionId} onRevealed={() => setDecisionId(null)} />
  }
  renderPlans({
    ...WITH_WORK,
    logs: { ...WITH_WORK.logs, question: { seq: 1, items: [question("other-question", ["other-plan"])] } },
    graph: { ...WITH_WORK.graph, nodes: [...WITH_WORK.graph.nodes, graphNode("question", "other-question", ["other-plan"])] },
  }, <Revealing />)
  await waitFor(() => expect(shownDecisions).toEqual(["question:other-question"]))
  expect(screen.getByRole("button", { name: "Global" })).toHaveAttribute("aria-pressed", "true")
})

it("draws only the session's plans in Local and every plan in Global", async () => {
  renderPlans(WITH_WORK, <AllPlans />)
  expect(await planNames()).toEqual(["my-plan"])

  press("Global")
  expect(await planNames()).toEqual(["my-plan", "other-plan"])
})

it("serves panel and graph with one read, and keeps the graph's layout through an answer with equal content", async () => {
  const answerWith = (approved: "yes" | "no") => structuredClone<Brainstorm>({
    ...WITH_WORK,
    settledPlans: {},
    logs: {
      ...WITH_WORK.logs,
      question: { seq: 1, items: [question("open-question", ["my-plan"])] },
      plan: { seq: 8, items: [{ ...planItem("my-plan", 7, ["mine"]), approved }] },
    },
    graph: {
      ...WITH_WORK.graph,
      nodes: [...WITH_WORK.graph.nodes, graphNode("question", "open-question", ["my-plan"])],
    },
  })
  const brainstormReads = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.get").length
  renderPlans(answerWith("no"), <>
    <FactorySidebar brainstormRef={REF} isFactorySession origin="mine" isShown onOpenItem={() => {}} selectedId={null} revealDecisionId={null} onRevealed={() => {}} />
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
  renderPlans({
    ...WITH_WORK,
    logs: {
      ...WITH_WORK.logs,
      question: { seq: 1, items: [question("open-question", ["my-plan"])] },
      specification: { seq: 1, items: [specification("specification", "my-plan", { from: ["my-plan"] })] },
    },
    graph: {
      ...WITH_WORK.graph,
      nodes: [
        ...WITH_WORK.graph.nodes,
        graphNode("question", "open-question", ["my-plan"]),
        graphNode("specification", "specification", ["my-plan"]),
      ],
    },
    work: { nodes: [planWork("my-plan"), planWork("other-plan")] },
  }, <AllPlans />)

  await waitFor(() => {
    const entries = within(screen.getByRole("list", { name: "Decisions by node" })).getAllByRole("listitem").map((entry) => entry.textContent)
    expect(entries).toEqual(["my-plan question:open-question", "my-plan plan:my-plan"])
  })
})

it("shows a card's brief on the first press, where approving edits the plan's item", async () => {
  renderPlans(WITH_WORK, <AllPlans />)
  await pressCard("my-plan")
  approve()

  await waitFor(() => expect(sentEdits()).toEqual([
    { repo: REF.repo, record: "plan", op: "edit", id: "my-plan", based_on_seq: 7, data: { approved: "yes" } },
  ]))
})
