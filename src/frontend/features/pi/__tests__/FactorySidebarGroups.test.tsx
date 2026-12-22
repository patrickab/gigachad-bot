// Tests of the Plans tab's groups (FactorySidebar): Planning, Building and Landed with their card counts, their start states
// (Building open, Planning open when it has cards, Landed closed), and the owner's toggles surviving a remount.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import type { BrainstormRecordName, GraphNode, GraphStatus } from "agent-factory/answers"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { narrowBrainstorm, type Brainstorm, type BrainstormItem, type BrainstormRef } from "@/lib/domain/brainstorm"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), loadFileViewerText: vi.fn(), writeRootFile: vi.fn(), ApiError }
})

vi.mock("@/lib/client/api", () => api)
vi.mock("@/lib/client/streams/factoryChanges", () => ({ observeFactoryChanges: () => () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { CAPTURED_TASKS_LIST } from "../../../lib/domain/__tests__/tasksListCaptured"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { FactorySidebar, isPlanGroupOpenAtFirst, type PlanGroup } from "../FactorySidebar"

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }

const SAMPLE = narrowBrainstorm(ANSWER_SAMPLES["brainstorm.get"])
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

const renderPanel = async (origin: string | null = null, otherOwnIds?: string[]) => {
  render(
    <TabContext.Provider value={{ tab: { id: "tab-1" } } as TabContextValue}>
      <FilePanelProvider>
        <FactorySidebar factory={{ brainstorm: REF, waves: [] }} origin={origin} otherOwnIds={otherOwnIds} />
        <FilePanelSlot />
      </FilePanelProvider>
    </TabContext.Provider>,
  )
  await within(plansPanel()).findByRole("button", { name: /^Building/ })
}
const plansPanel = () => screen.getByRole("tabpanel", { name: "Plans" })
const groupToggle = (title: string) => within(within(plansPanel()).getByRole("region", { name: title })).getAllByRole("button")[0]
const openStates = () => ["Planning", "Building", "Landed"].map((title) => groupToggle(title).getAttribute("aria-expanded"))
const answerWithout = (cardIds: string[]) => ({
  ...BRAINSTORM,
  logs: { ...BRAINSTORM.logs, idea: { seq: 1, items: BRAINSTORM.logs.idea.items.filter((item) => !cardIds.includes(item.id)) } },
  graph: { ...BRAINSTORM.graph, nodes: BRAINSTORM.graph.nodes.filter((node) => !cardIds.includes(node.id) && !node.from.some((id) => cardIds.includes(id))) },
})

describe("isPlanGroupOpenAtFirst", () => {
  it.each<[PlanGroup, number, boolean]>([
    ["building", 0, true], ["building", 2, true],
    ["planning", 0, false], ["planning", 1, true],
    ["landed", 0, false], ["landed", 3, false],
  ])("%s with %i cards opens: %s", (group, cardCount, isOpen) => {
    expect(isPlanGroupOpenAtFirst(group, cardCount)).toBe(isOpen)
  })
})

describe("Plans groups", () => {
  it("shows each group with its count of cards, no filter pills, Building and Planning open, Landed closed", async () => {
    await renderPanel()

    expect(["Planning", "Building", "Landed"].map((title) => groupToggle(title).textContent)).toEqual(["Planning3", "Building1", "Landed2"])
    expect(within(plansPanel()).queryByRole("group", { name: "Plans filter" })).toBeNull()
    expect(openStates()).toEqual(["true", "true", "false"])
    expect(within(plansPanel()).queryByRole("group", { name: "landed-plan" })).toBeNull()
  })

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
