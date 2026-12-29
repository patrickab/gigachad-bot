import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import type { BrainstormRecordName, GraphNode, GraphStatus } from "agent-factory/answers"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { SAMPLE_BRAINSTORM as SAMPLE } from "@/lib/domain/__tests__/brainstormSample"
import { planTree } from "../planTree"
import { type Brainstorm, type BrainstormItem, type BrainstormRef } from "@/lib/domain/brainstorm"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), listDecided: vi.fn(async () => []), loadFileViewerText: vi.fn(), writeRootFile: vi.fn(), ApiError }
})

vi.mock("@/lib/client/api", () => api)
vi.mock("../planTree", async (importActual) => {
  const actual = await importActual<typeof import("../planTree")>()
  return { ...actual, planTree: vi.fn(actual.planTree) }
})
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { CAPTURED_TASKS_LIST } from "@/lib/domain/__tests__/tasksListCaptured"
import { AgentWindowContext } from "../agentWindow"
import { FactorySidebar } from "../FactorySidebar"
import { BrainstormWithPage } from "./brainstormWithPage"

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }

const sampleItem = <R extends BrainstormRecordName>(record: R): BrainstormItem<R> => SAMPLE.logs[record].items[0]
const idea = (id: string, title: string, parked: "yes" | "no" = "no") =>
  ({ ...sampleItem("idea"), id, title, text: title, priority: 0, parked, from: [] })
const startedPlan = (id: string, name: string) =>
  ({ ...sampleItem("plan"), id, plan_name: name, approved: "yes" as const, architect: "no" as const, factory_plans: [`repo/${name}`], priority: 0, from: [] })
const graphNode = (kind: GraphNode["kind"], id: string, title: string, status: GraphStatus, from: string[] = []): GraphNode =>
  ({ ...SAMPLE.graph.nodes[0], kind, id, title, state: null, cost: 0, tokens: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, status, needsOwner: false, from })

/** One card per section but Landed, which has two: planning 3 (Needs you, Ideas, Parked), building 1, landed 2. */
const BRAINSTORM: Brainstorm = {
  ...SAMPLE, ...REF,
  work: { nodes: [] },
  logs: {
    idea: { seq: 1, items: [idea("iN", "Asking idea"), idea("iI", "Open idea"), idea("iL", "Landed idea"), idea("iP", "Parked idea", "yes")] },
    question: { seq: 1, items: [{ ...sampleItem("question"), id: "qN", title: "Which way?", text: "", from: ["iN"] }] },
    decision: { seq: 0, items: [] },
    plan: { seq: 1, items: [startedPlan("pB", "building-plan"), startedPlan("pL", "landed-plan")] },
    specification: { seq: 0, items: [] },
    point: { seq: 0, items: [] }, feedback: { seq: 0, items: [] },
  },
  graph: {
    nodes: [
      graphNode("idea", "iN", "Asking idea", "open"),
      graphNode("idea", "iI", "Open idea", "open"),
      graphNode("idea", "iL", "Landed idea", "landed"),
      graphNode("idea", "iP", "Parked idea", "parked"),
      graphNode("question", "qN", "Which way?", "open", ["iN"]),
      graphNode("plan", "pB", "building-plan", "building"),
      graphNode("plan", "pL", "landed-plan", "landed"),
    ],
    roots: ["iN", "iI", "iL", "iP", "pB", "pL"],
  },
}

const storedEntries = new Map<string, string>()
const storage = {
  getItem: (key: string) => storedEntries.get(key) ?? null,
  setItem: (key: string, value: string) => { storedEntries.set(key, value) },
  removeItem: (key: string) => { storedEntries.delete(key) },
}

beforeEach(() => {
  storedEntries.clear()
  vi.stubGlobal("localStorage", storage)
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return BRAINSTORM
    throw new api.ApiError("unknown", 404, "not_found")
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

/** No page is open and no decision is to be revealed. */
const NOTHING_OPEN = { selectedId: null, revealDecisionId: null, onRevealed: () => {} }

const renderPanel = async (origin: string | null = null, otherOwnIds?: string[]) => {
  render(<FactorySidebar brainstormRef={REF} hasBrainstorm={origin !== null} origin={origin} otherOwnIds={otherOwnIds} isShown onOpenItem={vi.fn()} {...NOTHING_OPEN} />)
  await within(plansPanel()).findByRole("button", { name: /^Building/ })
}
const plansPanel = () => document.body
const groupToggle = (title: string) => within(within(plansPanel()).getByRole("region", { name: title })).getAllByRole("button")[0]
const openStates = () => ["Planning", "Building", "Landed"].map((title) => groupToggle(title).getAttribute("aria-expanded"))
const answerWithout = (cardIds: string[]) => ({
  ...BRAINSTORM,
  logs: { ...BRAINSTORM.logs, idea: { seq: 1, items: BRAINSTORM.logs.idea.items.filter((item) => !cardIds.includes(item.id)) } },
  graph: { ...BRAINSTORM.graph, nodes: BRAINSTORM.graph.nodes.filter((node) => !cardIds.includes(node.id) && !node.from.some((id) => cardIds.includes(id))) },
})

describe("Plans groups", () => {
  it("starts Planning closed when it has no cards", async () => {
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.get") return answerWithout(["iN", "iI", "iP"])
      throw new api.ApiError("unknown", 404, "not_found")
    })
    await renderPanel()

    expect(groupToggle("Planning")).toHaveTextContent("Planning0")
    expect(openStates()).toEqual(["false", "true", "false"])
  })

  it("keeps the owner's toggles across a remount", async () => {
    await renderPanel()
    fireEvent.click(groupToggle("Building"))
    fireEvent.click(groupToggle("Landed"))
    expect(within(plansPanel()).getByRole("group", { name: "landed-plan" })).toBeInTheDocument()
    cleanup()

    await renderPanel()
    expect(openStates()).toEqual(["true", "false", "true"])
  })

  it("builds a plan's tree only once its group is open", async () => {
    const builtPlanIds = () => vi.mocked(planTree).mock.calls.map(([source]) => source.plan.id)
    vi.mocked(planTree).mockClear()
    await renderPanel()
    expect(new Set(builtPlanIds())).toEqual(new Set(["pB"]))

    fireEvent.click(groupToggle("Landed"))
    expect(builtPlanIds()).toContain("pL")
  })

  it("lists only the session's own cards and questions until switched to Global, and remembers the switch", async () => {
    const owners: Record<string, string[] | undefined> = { iI: ["mine"], pB: ["my-thread"], pL: ["other"], iN: ["other"], iP: undefined }
    const owned = <Item extends { id: string }>(log: { seq: number; items: Item[] }) =>
      ({ ...log, items: log.items.map((item) => ({ ...item, sessions: owners[item.id] })) })
    const { idea: ideas, plan: plans } = BRAINSTORM.logs
    const [task] = CAPTURED_TASKS_LIST.tasks
    const fastLaneTask = (id: string, origin: string) =>
      ({ ...task, id, title: id, origin, wave: null, plan: null, state: "running", interrupted: false })
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.get") return { ...BRAINSTORM, logs: { ...BRAINSTORM.logs, idea: owned(ideas), plan: owned(plans) } }
      if (action === "tasks.list") return { tasks: [fastLaneTask("my-task", "mine"), fastLaneTask("other-task", "other")] }
      throw new api.ApiError("unknown", 404, "not_found")
    })
    const counts = () => ["Planning", "Building", "Landed"].map((title) => groupToggle(title).textContent)
    const scope = (name: string) => screen.getByRole("button", { name })
    await renderPanel("mine", ["my-thread"])
    await waitFor(() => expect(counts()).toEqual(["Planning1", "Building2", "Landed0"]))
    expect(within(plansPanel()).queryByRole("region", { name: "Decide" })).toBeNull()

    fireEvent.click(scope("Global"))
    expect(counts()).toEqual(["Planning3", "Building3", "Landed2"])
    expect(within(plansPanel()).getByRole("region", { name: "Decide" })).toBeInTheDocument()
    cleanup()

    await renderPanel("mine", ["my-thread"])
    expect(scope("Global")).toHaveAttribute("aria-pressed", "true")
  })
})

describe("fast-lane cards in the overview", () => {
  const [RUNNING, DONE] = CAPTURED_TASKS_LIST.tasks
  const NOW = new Date("2026-12-16T12:00:00.000Z")
  const renderBrainstorm = (openAgentWindow = vi.fn()) => render(
    <AgentWindowContext.Provider value={openAgentWindow}>
      <BrainstormWithPage brainstormRef={REF} origin={null} />
    </AgentWindowContext.Provider>,
  )
  const answerWith = (tasks: unknown[]) => api.callFactory.mockImplementation(async (action: string) => {
    if (action === "tasks.list") return { tasks }
    return ANSWER_SAMPLES["brainstorm.get"]
  })

  beforeEach(() => { vi.useFakeTimers({ toFake: ["Date"], now: NOW }) })
  afterEach(() => { vi.useRealTimers() })

  it("lists a running task under Building with its label, state, cost and coder, which opens the agent window", async () => {
    const openAgentWindow = vi.fn()
    answerWith([RUNNING])
    renderBrainstorm(openAgentWindow)

    const card = await screen.findByRole("group", { name: RUNNING.title })
    expect(within(screen.getByRole("region", { name: "Building" })).getByRole("group", { name: RUNNING.title })).toBe(card)
    expect(card).toHaveTextContent("fast lane")
    expect(card).toHaveTextContent("working")
    fireEvent.click(within(card).getByRole("button", { name: /coder/ }))
    expect(openAgentWindow).toHaveBeenCalledWith(RUNNING.contextHandles.coder)
  })

  it("leaves a waiting task's question out of its card and Decide, and lists a merged one under Landed", async () => {
    const waiting = { ...RUNNING, id: "w1", title: "Waits", state: "waiting_answer", question: "Which branch?" }
    const merged = { ...DONE, at: "2026-12-15T10:00:00.000Z" }
    answerWith([waiting, merged])
    renderBrainstorm()

    const waitingCard = await screen.findByRole("group", { name: "Waits" })
    expect(waitingCard).not.toHaveTextContent("Which branch?")
    expect(within(waitingCard).queryByRole("button", { name: "Question waits · Decide" })).toBeNull()
    expect(screen.queryByRole("button", { name: /Which branch\?/ })).toBeNull()
    const landed = screen.getByRole("region", { name: "Landed" })
    fireEvent.click(within(landed).getByRole("button", { name: /Landed/ }))
    expect(within(landed).getByRole("group", { name: DONE.title })).toBeInTheDocument()
  })
})

it("offers to stop a plan being built and to delete a landed one, each after a question", async () => {
  render(<FactorySidebar brainstormRef={REF} hasBrainstorm={false} origin="session-1" isShown onOpenItem={vi.fn()} {...NOTHING_OPEN} />)
  const building = within(await screen.findByRole("group", { name: "building-plan" }))
  expect(building.queryByRole("button", { name: /^(Rename|Delete)$/ })).toBeNull()
  fireEvent.click(building.getByRole("button", { name: "Stop" }))
  expect(api.callFactory).not.toHaveBeenCalledWith("plans.stop", expect.anything(), expect.anything())
  fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Stop" }))
  await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("plans.stop", { repo: REF.repo, plan: "pB" }, { origin: "session-1" }))

  fireEvent.click(groupToggle("Landed"))
  const landed = within(screen.getByRole("group", { name: "landed-plan" }))
  expect(landed.queryByRole("button", { name: "Stop" })).toBeNull()
  expect(landed.getByRole("button", { name: "Delete" })).toBeInTheDocument()
})

it("offers changes to a plan only to a session, and says how to get them otherwise", async () => {
  const buttons = () => screen.queryAllByRole("button", { name: /^(Rename|Delete|Park|Unpark|Approve|Withdraw approval)$/ })
  await renderPanel(null)
  await waitFor(() => expect(screen.getAllByText("building-plan").length).toBeGreaterThan(0))
  expect(buttons()).toEqual([])
  expect(screen.getByText(/Send a first message/)).toBeInTheDocument()
  cleanup()
  render(<FactorySidebar brainstormRef={REF} hasBrainstorm={false} origin="session-1" isShown onOpenItem={vi.fn()} {...NOTHING_OPEN} />)
  await waitFor(() => expect(buttons().length).toBeGreaterThan(0))
  expect(screen.queryByText(/Send a first message/)).toBeNull()
})
