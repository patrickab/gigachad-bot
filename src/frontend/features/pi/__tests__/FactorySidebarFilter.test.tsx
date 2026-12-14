// Tests of the Plans tab's filter toggles (FactorySidebar): planning, building and landed start on with their card counts,
// switching one off hides exactly its sections, and the choice survives a remount.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import type { BrainstormRecordName, GraphNode, GraphStatus } from "agent-factory/answers"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { narrowBrainstorm, type Brainstorm, type BrainstormItem, type BrainstormRef } from "@/lib/domain/brainstorm"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), loadFileViewerText: vi.fn(), writeRootFile: vi.fn(), ApiError }
})

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/features/pi/piSocket", () => ({ observePiSocket: () => () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { FilePanelProvider, FilePanelSlot } from "@/features/editor/FilePanel"
import { FactorySidebar } from "../FactorySidebar"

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

const renderPanel = async () => {
  render(
    <TabContext.Provider value={{ tab: { id: "tab-1" } } as TabContextValue}>
      <FilePanelProvider>
        <FactorySidebar factory={{ brainstorm: REF, waves: [], tree: null, decisions: null, agents: null }} cards={{ notices: new Set(), revealNotice: vi.fn() }} onOpenContext={vi.fn()} />
        <FilePanelSlot />
      </FilePanelProvider>
    </TabContext.Provider>,
  )
  await within(plansPanel()).findByRole("group", { name: "Asking idea" })
}
const plansPanel = () => screen.getByRole("tabpanel", { name: "Plans" })
const filterToggle = (label: string) =>
  within(within(plansPanel()).getByRole("group", { name: "Plans filter" })).getByRole("button", { name: (name) => name.startsWith(label) })
const sectionTitles = () => within(plansPanel()).getAllByRole("region").map((region) => region.getAttribute("aria-label"))

describe("Plans filter", () => {
  it("starts with every toggle on, each with its count of cards", async () => {
    await renderPanel()

    const toggles = ["Planning", "Building", "Landed"].map(filterToggle)
    expect(toggles.map((toggle) => toggle.getAttribute("aria-pressed"))).toEqual(["true", "true", "true"])
    expect(toggles.map((toggle) => toggle.textContent)).toEqual(["Planning3", "Building1", "Landed2"])
    expect(sectionTitles()).toEqual(["Needs you", "Building", "Ideas", "Landed", "Parked"])
  })

  it.each([
    ["Planning", ["Building", "Landed"]],
    ["Building", ["Needs you", "Ideas", "Landed", "Parked"]],
    ["Landed", ["Needs you", "Building", "Ideas", "Parked"]],
  ])("switching %s off hides exactly its sections", async (label, remainingSections) => {
    await renderPanel()
    fireEvent.click(filterToggle(label))

    expect(filterToggle(label)).toHaveAttribute("aria-pressed", "false")
    expect(sectionTitles()).toEqual(remainingSections)
  })

  it("keeps the choice across a remount", async () => {
    await renderPanel()
    fireEvent.click(filterToggle("Building"))
    fireEvent.click(filterToggle("Landed"))
    cleanup()

    await renderPanel()
    expect(filterToggle("Planning")).toHaveAttribute("aria-pressed", "true")
    expect(filterToggle("Building")).toHaveAttribute("aria-pressed", "false")
    expect(filterToggle("Landed")).toHaveAttribute("aria-pressed", "false")
    expect(sectionTitles()).toEqual(["Needs you", "Ideas", "Parked"])
  })
})
