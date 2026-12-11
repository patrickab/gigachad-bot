// Tests of the Brainstorm tab (FactorySidebar, BrainstormCards) over the flat overview: sections, closed and opened cards,
// references, the plan detail window, robustness, placeholders and the file-panel tab.
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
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
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { FilePanelProvider, FilePanelSlot, useOpenFile } from "@/features/editor/FilePanel"
import { BtwTab } from "../BtwPanel"
import type { BtwThread } from "../btw"
import { FactoryBrainstorm, FactorySidebar } from "../FactorySidebar"

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }

// Every item and node is an element of the published `brainstorm.get` sample with the fields its case is about overridden.
const SAMPLE = narrowBrainstorm(ANSWER_SAMPLES["brainstorm.get"])
const sampleItem = <R extends BrainstormRecordName>(record: R): BrainstormItem<R> => SAMPLE.logs[record].items[0]
const idea = (id: string, title: string, parked: "yes" | "no" = "no") =>
  ({ ...sampleItem("idea"), id, title, text: `${title}, in detail`, priority: 0, parked, from: [] })
const question = (id: string, title: string, text: string, from: string[]) => ({ ...sampleItem("question"), id, title, text, from })
const decision = (id: string, title: string, from: string[]) => ({ ...sampleItem("decision"), id, title, text: "Because", from })
const plan = (id: string, name: string, approved: "yes" | "no", factoryPlans: string[]) => ({
  ...sampleItem("plan"), id, plan_name: name, approved, architect: "no" as const, factory_plans: factoryPlans, priority: 0, from: [],
})
const specification = (id: string, planName: string, title: string, repo: string, from: string[]) => ({
  ...sampleItem("specification"), id, plan_name: planName, title, repo, today: [], requirements: ["Must"], constraints: [], priority: 0, from,
})
const graphNode = (kind: GraphNode["kind"], id: string, title: string, status: GraphStatus, from: string[] = [], extra: Partial<GraphNode> = {}): GraphNode =>
  ({ ...SAMPLE.graph.nodes[0], kind, id, title, state: null, cost: 0, tokens: { input: 0, output: 0 }, status, needsOwner: false, from, ...extra })

/**
 * - Map idea: an open question (Needs you), one of two ideas the landed plan lean-3 comes from
 * - Root idea: landed; its question answered by a decision, and an owner decision, both in lean-3's chain
 * - overview: not approved (Needs you); building-plan: started, one reviewing wave and a dangling link
 */
const BRAINSTORM: Brainstorm = {
  ...SAMPLE, ...REF,
  logs: {
    idea: { seq: 1, items: [idea("iA", "Map idea"), idea("iB", "Root idea"), idea("iP", "Parked idea", "yes")] },
    question: {
      seq: 1,
      items: [
        question("qA", "Where does it go?", "Filed at the lowest common directory", ["iA"]),
        question("qB", "Which store?", "", ["iB"]),
      ],
    },
    decision: { seq: 1, items: [decision("dB", "One store", ["qB"]), decision("dD", "Use typed fields", ["iB"])] },
    plan: {
      seq: 1,
      items: [
        plan("pL", "lean-3", "yes", ["repo/lean-3"]), plan("pN", "overview", "no", []), plan("pB", "building-plan", "yes", ["repo/building-plan"]),
      ],
    },
    specification: {
      seq: 1,
      items: [
        specification("sL1", "lean-3", "Typed store", "", ["dB", "dD"]),
        specification("sL2", "lean-3", "Map pages", "", ["iA"]),
        specification("sN", "overview", "feat(pi): flat overview", "/git/gigachad-bot", []),
        specification("sB", "building-plan", "Build it", "", ["missing-id"]),
      ],
    },
    point: { seq: 0, items: [] }, feedback: { seq: 0, items: [] },
  },
  graph: {
    nodes: [
      graphNode("idea", "iA", "Map idea", "open"),
      graphNode("idea", "iB", "Root idea", "landed", [], { cost: 5, tokens: { input: 1200, output: 34 } }),
      graphNode("idea", "iP", "Parked idea", "parked"),
      graphNode("question", "qA", "Where does it go?", "open", ["iA"]),
      graphNode("question", "qB", "Which store?", "answered", ["iB"]),
      graphNode("decision", "dB", "One store", "landed", ["qB"]),
      graphNode("decision", "dD", "Use typed fields", "landed", ["iB"]),
      graphNode("specification", "sL1", "Typed store", "landed", ["dB", "dD"]),
      graphNode("specification", "sL2", "Map pages", "landed", ["iA"]),
      graphNode("specification", "sN", "feat(pi): flat overview", "planned"),
      graphNode("specification", "sB", "Build it", "building", ["missing-id"], { missing: ["missing-id"] }),
      graphNode("plan", "pL", "lean-3", "landed", [], { cost: 70.67, tokens: { input: 5000, output: 900 } }),
      graphNode("plan", "pN", "overview", "planned"),
      graphNode("plan", "pB", "building-plan", "building"),
      { ...graphNode("wave", "wB", "m1/w1: Build", "building", ["sB"]), state: "reviewing" },
      graphNode("future" as GraphNode["kind"], "x1", "From a newer factory", "open"),
    ],
    roots: ["iA", "iB", "iP", "pL", "pN", "pB", "x1"],
  },
}

const scrolledCards: Element[] = []

beforeAll(() => {
  Element.prototype.scrollIntoView = function (this: Element) { scrolledCards.push(this) }
})

beforeEach(() => {
  scrolledCards.length = 0
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return BRAINSTORM
    throw new api.ApiError("unknown", 404, "not_found")
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const renderBrainstorm = async (onOpenContext = vi.fn()) => {
  render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={onOpenContext} />)
  await screen.findByRole("group", { name: "Map idea" })
}
const section = (title: string) => screen.getByRole("region", { name: title })
const sectionToggle = (title: string) => within(section(title)).getAllByRole("button")[0]
const card = (title: string) => screen.getByRole("group", { name: title })

describe("FactoryBrainstorm overview", () => {
  it("draws the non-empty sections in order with their counts, Landed and Parked closed, and only Docs in the header", async () => {
    const onOpenContext = vi.fn()
    await renderBrainstorm(onOpenContext)

    const sectionTitles = screen.getAllByRole("region").map((region) => region.getAttribute("aria-label"))
    expect(sectionTitles).toEqual(["Needs you", "Building", "Landed", "Parked"])
    expect(sectionToggle("Needs you")).toHaveTextContent("Needs you2")
    expect(sectionToggle("Landed")).toHaveAttribute("aria-expanded", "false")
    expect(sectionToggle("Landed")).toHaveTextContent("Landed2")
    expect(sectionToggle("Parked")).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryByRole("group", { name: "lean-3" })).toBeNull()
    expect(screen.queryByRole("button", { name: "Only open" })).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "Docs" }))
    expect(onOpenContext).toHaveBeenCalledWith({ kind: "docs", repo: "/git/repo" })
  })

  it("keeps what waits on the owner readable on closed cards, with the accent only there", async () => {
    await renderBrainstorm()

    const mapIdea = card("Map idea")
    expect(within(mapIdea).getByText("Filed at the lowest common directory")).toBeInTheDocument()
    expect(within(mapIdea).getAllByRole("img", { name: "needs you" })).toHaveLength(2)
    const overview = card("overview")
    expect(within(overview).getByText("feat(pi): flat overview")).toBeInTheDocument()
    expect(within(overview).getByText("gigachad-bot")).toBeInTheDocument()
    expect(within(overview).getByText("1 specification")).toBeInTheDocument()
    expect(within(card("building-plan")).queryByRole("img", { name: "needs you" })).toBeNull()
  })

  it("draws a plan reached from two ideas once, with cost on plans only and no token counts", async () => {
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed"))

    expect(screen.getAllByRole("group", { name: "lean-3" })).toHaveLength(1)
    expect(within(card("lean-3")).getByLabelText("Cost")).toHaveTextContent("$70.67")
    expect(within(card("lean-3")).getByText("2/2 landed")).toBeInTheDocument()
    expect(within(card("Root idea")).queryByLabelText("Cost")).toBeNull()
    expect(screen.queryByText(/↑/)).toBeNull()
  })

  it("opens the referred card in its closed section and shows the landed plan's chain, each record once", async () => {
    await renderBrainstorm()

    fireEvent.click(within(card("Map idea")).getByRole("button", { name: "lean-3" }))
    expect(sectionToggle("Landed")).toHaveAttribute("aria-expanded", "true")
    const landedPlan = card("lean-3")
    expect(scrolledCards).toEqual([landedPlan])
    expect(within(landedPlan).getAllByRole("button", { name: "Root idea" })).toHaveLength(1)
    expect(within(landedPlan).getAllByRole("button", { name: "Map idea" })).toHaveLength(1)
    expect(within(landedPlan).getAllByText("Which store? → One store")).toHaveLength(1)
    expect(within(landedPlan).getAllByText("Use typed fields")).toHaveLength(1)
    expect(within(landedPlan).getByText("Typed store")).toBeInTheDocument()

    fireEvent.click(within(landedPlan).getByRole("button", { name: "Root idea" }))
    expect(within(card("Root idea")).getByRole("button", { name: "Root idea", expanded: true })).toBeInTheDocument()
  })

  it("opens a specification's plan detail from its stage", async () => {
    await renderBrainstorm()
    const buildingPlan = card("building-plan")
    fireEvent.click(within(buildingPlan).getByRole("button", { name: "building-plan" }))
    fireEvent.click(within(buildingPlan).getByRole("button", { name: "reviewing" }))

    expect(await screen.findByRole("dialog", { name: "Plan" })).toBeInTheDocument()
    expect(api.callFactory).toHaveBeenCalledWith("plans.get", { plan: "repo/building-plan" })
  })

  it("renders an unknown node kind and a dangling link without error", async () => {
    await renderBrainstorm()
    expect(screen.queryByText("From a newer factory")).toBeNull()
    fireEvent.click(within(card("building-plan")).getByRole("button", { name: "building-plan" }))
    expect(within(card("building-plan")).getByText("Build it")).toBeInTheDocument()
  })

  it("renders items older than their record's fields: an idea without parked, a plan without factory_plans, a specification without constraints", async () => {
    const withoutField = <T extends object>(item: T, field: keyof T) =>
      Object.fromEntries(Object.entries(item).filter(([key]) => key !== field)) as T
    const { idea: ideaLog, plan: planLog, specification: specificationLog } = BRAINSTORM.logs
    const oldBrainstorm: Brainstorm = {
      ...BRAINSTORM,
      logs: {
        ...BRAINSTORM.logs,
        idea: { ...ideaLog, items: ideaLog.items.map((item) => (item.id === "iA" ? withoutField(item, "parked") : item)) },
        plan: { ...planLog, items: planLog.items.map((item) => (item.id === "pN" ? withoutField(item, "factory_plans") : item)) },
        specification: {
          ...specificationLog,
          items: specificationLog.items.map((item) => (item.id === "sN" ? withoutField(item, "constraints") : item)),
        },
      },
    }
    api.callFactory.mockImplementation(async () => oldBrainstorm)
    await renderBrainstorm()

    expect(within(section("Needs you")).getByRole("group", { name: "Map idea" })).toBeInTheDocument()
    const overview = card("overview")
    expect(within(overview).getByRole("button", { name: "Approve" })).toBeInTheDocument()
    fireEvent.click(within(overview).getByRole("button", { name: "feat(pi): flat overview" }))
    expect(within(overview).getByRole("button", { name: "Constraints" })).toBeInTheDocument()
  })

  it("says it is loading, then why the brainstorm could not be read, instead of showing an empty tab", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {})
    let failRead: (cause: Error) => void = () => {}
    api.callFactory.mockImplementation(() => new Promise((_, reject) => { failRead = reject }))
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />)
    expect(screen.getByText("Loading the brainstorm…")).toBeInTheDocument()

    await act(async () => failRead(new api.ApiError("undefined is not an object", 500, "failed")))
    expect(screen.getByRole("alert")).toHaveTextContent("The brainstorm could not be read: undefined is not an object")
    expect(screen.queryByText("Loading the brainstorm…")).not.toBeInTheDocument()
  })
})

function WorkingDirectory({ directory }: { directory: string }) {
  useTabWorkingDirectory(directory)
  return null
}

function OpenFileButton({ path }: { path: string }) {
  const openFile = useOpenFile()
  return <button onClick={() => openFile(path)}>open file</button>
}

describe("FactorySidebar in the file panel", () => {
  it("shares one panel with btw and an open file: tabs in order, the file named relative to the working directory", async () => {
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
    const tab = { tab: { id: "tab-1" } } as TabContextValue
    const btwThread: BtwThread = { id: "btw-1", question: "why?", answer: "", status: "streaming", followUps: [], createdAt: "2026-01-01T00:00:00Z" }
    const btwActions = { followUp: vi.fn(), cancel: vi.fn(), dismiss: vi.fn() }
    render(
      <TabContext.Provider value={tab}>
        <FilePanelProvider>
          <WorkingDirectory directory="/git/repo" />
          <FactorySidebar brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />
          <BtwTab threads={[btwThread]} actions={btwActions} />
          <OpenFileButton path="/git/repo/docs/plot.png" />
          <FilePanelSlot />
        </FilePanelProvider>
      </TabContext.Provider>,
    )
    const tabNames = () => screen.getAllByRole("tab").map((tabButton) => tabButton.textContent)
    expect(tabNames()).toEqual(["Brainstorm", "btw"])
    expect(screen.getByRole("tab", { name: "btw" })).toHaveAttribute("aria-selected", "true")

    fireEvent.click(screen.getByRole("button", { name: "open file" }))
    expect(await screen.findByRole("tab", { name: "docs/plot.png" })).toBeInTheDocument()
    expect(screen.getAllByRole("complementary", { name: "File panel" })).toHaveLength(1)
    expect(tabNames()).toEqual(["Brainstorm", "btw", "docs/plot.png"])
    expect(screen.getByRole("tab", { name: "docs/plot.png" })).toHaveAttribute("aria-selected", "true")

    fireEvent.click(screen.getByRole("tab", { name: "Brainstorm" }))
    expect(screen.getByRole("tab", { name: "Brainstorm" })).toHaveAttribute("aria-selected", "true")
    expect(await screen.findByRole("group", { name: "Map idea" })).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Close btw" }))
    expect(btwActions.dismiss).toHaveBeenCalledWith("btw-1")
  })
})
