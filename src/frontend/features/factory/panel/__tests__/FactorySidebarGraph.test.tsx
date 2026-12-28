import { useMemo, useState } from "react"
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
  PlanGraphSurface: function FakeSurface({ work, shownPlanIds, factsById, unloadedPlans, onSelect }: {
    work: WorkGraph; shownPlanIds: ReadonlySet<string>; factsById: ReadonlyMap<string, NodeFacts>; unloadedPlans: UnloadedPlans | null
    onSelect: (id: string) => void
  }) {
    useMemo(() => { drawing.layoutCount += 1 }, [work, shownPlanIds, factsById, unloadedPlans?.settledById]) // eslint-disable-line react-hooks/exhaustive-deps
    return <div role="group" aria-label="Plan graph">
      <ul aria-label="Decisions by node">
        {work.nodes.flatMap(({ id }) => (factsById.get(id)?.decisions ?? []).map((item) => <li key={`${id} ${item.id}`}>{`${id} ${item.id}`}</li>))}
      </ul>
      {work.nodes.filter((node) => shownPlanIds.has(node.id)).map((node) => (
        <button key={node.id} type="button" onClick={() => onSelect(node.id)}>{node.title}</button>
      ))}
    </div>
  },
}))

import { FactoryItemPage } from "../FactoryItemPage"
import { FactorySidebar } from "../FactorySidebar"

function Factory() {
  const [itemId, setItemId] = useState<string | null>(null)
  const open = ({ documentId }: { documentId: string }) => setItemId(documentId)
  return <>
    <FactorySidebar brainstormRef={REF} hasBrainstorm origin="mine" isShown onOpenItem={open} selectedId={itemId} />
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

const renderPlans = (answer: Brainstorm) => {
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return answer
    if (action === "brainstorm.call") return {}
    throw new api.ApiError("unknown", 404, "not_found")
  })
  render(<Factory />)
}
const viewSwitch = () => screen.queryByRole("group", { name: "Show plans as" })
const findGraph = () => screen.findByRole("group", { name: "Plan graph" })
const findList = () => screen.findByRole("region", { name: "Planning" })
const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
const page = () => within(screen.getByRole("region", { name: "Page" }))
const openPlan = async (name: string) => fireEvent.click(within(await findGraph()).getByRole("button", { name }))
const approve = () => fireEvent.click(page().getAllByRole("button", { name: "Approve" })[0])
const sentEdits = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.call").map(([, params]) => params)

it("shows the graph first; the switch leads to the list and is remembered", async () => {
  renderPlans(WITH_WORK)
  await findGraph()
  expect(screen.queryByRole("region", { name: "Planning" })).toBeNull()

  press("Tree")
  await findList()
  expect(screen.queryByRole("group", { name: "Plan graph" })).toBeNull()
  cleanup()

  renderPlans(WITH_WORK)
  await findList()
  expect(screen.getByRole("button", { name: "Tree" })).toHaveAttribute("aria-pressed", "true")
})

it("shows the list and no switch for an answer without `work`", async () => {
  renderPlans(WITHOUT_WORK)
  await findList()
  expect(viewSwitch()).toBeNull()
  expect(screen.getByRole("group", { name: "Plans of" })).toBeInTheDocument()
  expect(screen.queryByRole("group", { name: "Plan graph" })).toBeNull()
})

it("draws only the session's plans in Local and every plan in Global", async () => {
  renderPlans(WITH_WORK)
  const planNames = () => within(screen.getByRole("group", { name: "Plan graph" })).getAllByRole("button").map((button) => button.textContent)
  await findGraph()
  expect(planNames()).toEqual(["my-plan"])

  press("Global")
  expect(planNames()).toEqual(["my-plan", "other-plan"])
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
  renderPlans(answerWith("no"))
  await findGraph()
  expect(viewSwitch()).toBeInTheDocument()
  expect(brainstormReads()).toBe(1)
  await openPlan("my-plan")
  const layoutsBefore = drawing.layoutCount

  api.callFactory.mockImplementation(async (action: string) => (action === "brainstorm.get" ? answerWith("yes") : {}))
  approve()
  await page().findAllByRole("button", { name: "Withdraw approval" })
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
  })

  await waitFor(() => {
    const entries = within(screen.getByRole("list", { name: "Decisions by node" })).getAllByRole("listitem").map((entry) => entry.textContent)
    expect(entries).toEqual(["my-plan question:open-question", "my-plan plan:my-plan", "wave-1 ask:of-wave", "task-1 ask:of-task"])
  })
})

it("opens a card as its page, where approving edits of the plan's item", async () => {
  renderPlans(WITH_WORK)
  await findGraph()
  await openPlan("my-plan")
  approve()

  await waitFor(() => expect(sentEdits()).toEqual([
    { repo: REF.repo, record: "plan", op: "edit", id: "my-plan", based_on_seq: 7, data: { approved: "yes" } },
  ]))
})
