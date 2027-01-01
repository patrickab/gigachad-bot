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

import { FactoryGraphPage } from "../FactoryGraphPage"
import { FactoryItemPage } from "../FactoryItemPage"
import { FactorySidebar } from "../FactorySidebar"
import { switchPlanScope } from "../usePlanPages"
import { brainstormOf, graphNode, plan, question, REF, specification } from "./brainstormBuilders"

const OWN_IDS = new Set(["mine"])

/** The session's tree, its graph and the page of what was opened in either. */
function FactoryView({ openItemId = null }: { openItemId?: string | null }) {
  const [itemId, setItemId] = useState(openItemId)
  const shared = { brainstormRef: REF, viewOf: "session", origin: "mine", ownIds: OWN_IDS, isShown: true, onOpenItem: setItemId } as const
  return <>
    <section aria-label="Tree"><FactorySidebar {...shared} selectedId={itemId} onOpenAnalytics={() => {}} /></section>
    <FactoryGraphPage {...shared} openItemId={itemId} />
    {itemId && <section aria-label="Page"><FactoryItemPage key={itemId} brainstormRef={REF} origin="mine" itemId={itemId} isShown discussion={null} onOpenItem={setItemId} /></section>}
  </>
}

const planItem = (id: string, seq: number, sessions: string[]) => plan(id, { seq, approved: "no", sessions })
const planWork = (id: string): WorkNode =>
  ({ kind: "plan", id, title: id, state: "draft", why: null, progress: null, parent: null, after: [], actions: ["approve", "edit_links"] })

const WITH_WORK: Brainstorm = {
  ...brainstormOf({
    plan: [planItem("my-plan", 7, ["mine"]), planItem("other-plan", 8, ["other"])],
    specification: [specification("my-goal", "my-plan", { from: ["my-plan"] })],
  }, [], { "my-plan": "planned", "other-plan": "planned" }),
  work: { nodes: [planWork("my-plan"), planWork("other-plan")] },
}

afterEach(() => {
  api.callFactory.mockReset()
  switchPlanScope("session", "local")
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

it("shares one selection: a goal opened in the tree lights its latest wave, a wave opened in the graph its goal", async () => {
  const wave = (id: string) => graphNode("wave", id, ["goal"], { state: "running" })
  const started = { ...planItem("my-plan", 7, ["mine"]), approved: "yes" as const, factory_plans: ["my-plan"] }
  const running = (id: string): WorkNode => ({ ...planWork(id), state: "running" })
  renderPlans({
    ...WITH_WORK,
    logs: { ...WITH_WORK.logs, plan: { seq: 8, items: [started] }, specification: { seq: 1, items: [specification("goal", "my-plan", { title: "The goal", from: ["my-plan"] })] } },
    graph: { ...WITH_WORK.graph, nodes: [graphNode("plan", "my-plan", [], { status: "building" }), graphNode("specification", "goal", ["my-plan"]), wave("wave-1"), wave("wave-2")] },
    work: { nodes: [running("my-plan"), ...["wave-1", "wave-2"].map((id): WorkNode => ({ ...running(id), kind: "wave", parent: "my-plan" }))] },
  }, <FactoryView />)
  const goalRow = () => within(screen.getByRole("region", { name: "Tree" })).getByRole("button", { name: "The goal" })
  await findGraph()
  fireEvent.click(goalRow())
  expect(screen.getByRole("status", { name: "Selected node" })).toHaveTextContent("wave-2")

  await pressCard("my-plan")
  expect(goalRow()).not.toHaveAttribute("aria-current", "true")
  cleanup()
  render(<FactoryView openItemId="wave-1" />)
  await findGraph()
  expect(goalRow()).toHaveAttribute("aria-current", "true")
})

it("draws the plans the tree lists: the session's in Local, every one in Global", async () => {
  renderPlans(WITH_WORK, <FactoryView />)
  expect(await planNames()).toEqual(["my-plan"])

  press("Global")
  expect(await planNames()).toEqual(["my-plan", "other-plan"])
})

it("opens on the session's own plans again after every plan was shown", async () => {
  renderPlans(WITH_WORK, <FactoryView />)
  press("Global")
  cleanup()
  renderPlans(WITH_WORK, <FactoryView />)
  expect(await planNames()).toHaveLength(1)
})

it("serves panel and graph with one read, and keeps the graph's layout through an answer with equal content", async () => {
  const answerWith = (architect: "yes" | "no") => structuredClone<Brainstorm>({
    ...WITH_WORK,
    settledPlans: {},
    logs: {
      ...WITH_WORK.logs,
      question: { seq: 1, items: [question("open-question", ["my-plan"])] },
      plan: { seq: 8, items: [{ ...planItem("my-plan", 7, ["mine"]), architect }] },
    },
    graph: {
      ...WITH_WORK.graph,
      nodes: [...WITH_WORK.graph.nodes, graphNode("question", "open-question", ["my-plan"])],
    },
  })
  const brainstormReads = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.get").length
  renderPlans(answerWith("no"), <FactoryView />)
  await findGraph()
  expect(brainstormReads()).toBe(1)
  await pressCard("my-plan")
  const layoutsBefore = drawing.layoutCount

  api.callFactory.mockImplementation(async (action: string) => (action === "brainstorm.get" ? answerWith("yes") : {}))
  fireEvent.click(page().getByRole("switch", { name: "architect" }))
  await waitFor(() => expect(page().getByRole("switch", { name: "architect", checked: true })).toBeInTheDocument())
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
  }, <FactoryView />)

  await waitFor(() => {
    const entries = within(screen.getByRole("list", { name: "Decisions by node" })).getAllByRole("listitem").map((entry) => entry.textContent)
    expect(entries).toEqual(["my-plan question:open-question", "my-plan plan:my-plan"])
  })
})

it("shows a card's brief on the first press, where approving edits the plan's item", async () => {
  renderPlans(WITH_WORK, <FactoryView />)
  await pressCard("my-plan")
  approve()

  await waitFor(() => expect(sentEdits()).toEqual([
    { repo: REF.repo, record: "plan", op: "edit", id: "my-plan", based_on_seq: 7, data: { approved: "yes" } },
  ]))
})
