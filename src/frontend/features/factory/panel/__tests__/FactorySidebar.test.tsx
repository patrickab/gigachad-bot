// Tests of the Brainstorm tab (FactorySidebar, BrainstormCards, BrainstormDocument) over the flat overview: sections, cards,
// documents and their tabs, the way back, the stored open document, the plan's architect window, robustness, placeholders and
// the file-panel tab with its Plans and Analytics tabs.
import { useRef, type ComponentProps } from "react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MessageCircleQuestion } from "lucide-react"
import type { BrainstormRecordName, GraphStatus } from "agent-factory/answers"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { narrowBrainstorm, type Brainstorm, type BrainstormGraphNode, type BrainstormItem, type BrainstormRef } from "@/lib/domain/brainstorm"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), loadFileViewerText: vi.fn(), writeRootFile: vi.fn(), listDecided: vi.fn(async () => []), listOpenAsks: vi.fn(async () => []), updateUserSettings: vi.fn(async () => ({})), ApiError }
})

const notices = vi.hoisted(() => ({ listeners: new Set<() => unknown>() }))

vi.mock("@/lib/client/api", () => api)
vi.mock("@/lib/client/streams/factoryChanges", () => ({
  observeFactoryChanges: (listener: () => unknown) => {
    notices.listeners.add(listener)
    return () => notices.listeners.delete(listener)
  },
}))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { CAPTURED_RELEASE_STATUS } from "@/lib/domain/__tests__/releaseStatusCaptured"
import { CAPTURED_TASKS_LIST } from "@/lib/domain/__tests__/tasksListCaptured"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { FilePanelProvider, FilePanelSlot, FilePanelToggle, PinnedPanel, useOpenFile } from "@/features/editor/FilePanel"
import { AgentWindowContext } from "../agentWindow"
import { FactoryBrainstorm, FactorySidebar } from "../FactorySidebar"

/** The brainstorm in a scrolling element, as the factory panel shows it. */
function ScrolledBrainstorm(props: Omit<ComponentProps<typeof FactoryBrainstorm>, "scrollerRef">) {
  const scrollerRef = useRef<HTMLDivElement>(null)
  return <div ref={scrollerRef} className="overflow-y-auto"><FactoryBrainstorm {...props} scrollerRef={scrollerRef} /></div>
}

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
const graphNode = (kind: BrainstormGraphNode["kind"], id: string, title: string, status: GraphStatus, from: string[] = [], extra: Partial<BrainstormGraphNode> = {}): BrainstormGraphNode =>
  ({ ...SAMPLE.graph.nodes[0], kind, id, title, state: null, cost: 0, tokens: { input: 0, output: 0 }, status, needsOwner: false, from, ...extra })

/**
 * - Map idea: an open question (Needs you), one of two ideas the landed plan lean-3 comes from
 * - Root idea: landed; its question answered by a decision, and an owner decision, both in lean-3's chain
 * - overview: not approved (Needs you); building-plan: started, one reviewing wave and a dangling link
 */
const BRAINSTORM: Brainstorm = {
  ...SAMPLE, ...REF,
  // Without the plan graph the panel shows the list these tests read
  work: undefined,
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
      graphNode("agent", "architect:repo/building-plan", "Planner", "building", ["pB"], {
        agent: { role: "architect", tier: "huge", model: null, thinking: null, cacheShare: null, handle: "architect:repo/building-plan", sessionIds: [] },
      }),
      graphNode("future" as BrainstormGraphNode["kind"], "x1", "From a newer factory", "open"),
    ],
    roots: ["iA", "iB", "iP", "pL", "pN", "pB", "x1"],
  },
}

const scrolledCards: Element[] = []

beforeAll(() => {
  Element.prototype.scrollIntoView = function (this: Element) { scrolledCards.push(this) }
})

const storedEntries = new Map<string, string>()
const storage = {
  getItem: (key: string) => storedEntries.get(key) ?? null,
  setItem: (key: string, value: string) => { storedEntries.set(key, value) },
  removeItem: (key: string) => { storedEntries.delete(key) },
}

beforeEach(() => {
  scrolledCards.length = 0
  storedEntries.clear()
  vi.stubGlobal("localStorage", storage)
  // A thread socket that never opens: each opening would read the asks and decisions again, at its own moment
  vi.stubGlobal("WebSocket", class { send() {} close() {} })
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return BRAINSTORM
    throw new api.ApiError("unknown", 404, "not_found")
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const renderBrainstorm = async (brainstormRef = REF) => {
  render(<ScrolledBrainstorm brainstormRef={brainstormRef} origin="session-1" />)
  await screen.findByRole("group", { name: "Map idea" })
}
const section = (title: string) => screen.getByRole("region", { name: title })
const sectionToggle = (title: string) => within(section(title)).getAllByRole("button")[0]
const card = (title: string) => screen.getByRole("group", { name: title })
const documentPage = (title: string) => screen.getByRole("article", { name: title })

describe("FactoryBrainstorm overview", () => {
  it("draws the groups with their counts and Planning's non-empty sections, Landed and Parked closed", async () => {
    await renderBrainstorm()

    const sectionTitles = screen.getAllByRole("region").map((region) => region.getAttribute("aria-label"))
    expect(sectionTitles).toEqual(["Decide", "Planning", "Needs you", "Parked", "Building", "Landed"])
    expect(sectionToggle("Planning")).toHaveTextContent("Planning3")
    expect(sectionToggle("Needs you")).toHaveTextContent("Needs you2")
    expect(sectionToggle("Landed")).toHaveAttribute("aria-expanded", "false")
    expect(sectionToggle("Landed")).toHaveTextContent("Landed2")
    expect(sectionToggle("Parked")).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryByRole("group", { name: "lean-3" })).toBeNull()
    expect(screen.queryByRole("button", { name: "Only open" })).toBeNull()
    expect(screen.queryByRole("button", { name: "Docs" })).toBeNull()
  })

  it("links what waits on the owner from the cards to its Decide row, with the accent only there", async () => {
    await renderBrainstorm()

    const mapIdea = card("Map idea")
    expect(within(mapIdea).queryByText("Filed at the lowest common directory")).toBeNull()
    expect(within(mapIdea).getAllByRole("img", { name: "needs you" })).toHaveLength(2)
    fireEvent.click(within(mapIdea).getByRole("button", { name: "1 open question · Decide" }))
    expect(within(section("Decide")).getByText("Filed at the lowest common directory")).toBeInTheDocument()
    expect(scrolledCards.map((element) => element.getAttribute("data-decision-id"))).toEqual(["question:qA"])
    const overview = card("overview")
    expect(within(overview).getByText("flat overview")).toBeInTheDocument()
    expect(within(overview).getByText("1 specification")).toBeInTheDocument()
    expect(within(card("building-plan")).queryByRole("img", { name: "needs you" })).toBeNull()
  })

  it("draws a plan reached from two ideas once, with its cost only in the tree's cost column and no token counts", async () => {
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed"))

    expect(screen.getAllByRole("group", { name: "lean-3" })).toHaveLength(1)
    expect(within(card("lean-3")).getByText("2/2 landed")).toBeInTheDocument()
    expect(within(card("lean-3")).queryByLabelText("Cost")).toBeNull()
    expect(card("Root idea").querySelector("[data-column='cost']")).toBeNull()
    expect(screen.queryByText(/↑/)).toBeNull()
  })

  it("opens a card's document with real headings and an outline, while the list keeps decisions and requirements out", async () => {
    await renderBrainstorm()
    expect(screen.queryByText("Must")).toBeNull()
    fireEvent.click(sectionToggle("Landed"))
    expect(within(card("Root idea")).queryByText("Use typed fields")).toBeNull()

    fireEvent.click(within(card("Map idea")).getByRole("button", { name: "lean-3" }))
    const page = documentPage("lean-3")
    expect(screen.queryByRole("region", { name: "Needs you" })).toBeNull()
    expect(within(page).getByRole("heading", { level: 2, name: "lean-3" })).toBeInTheDocument()
    const headings = within(page).getAllByRole("heading", { level: 3 }).map((heading) => heading.textContent)
    expect(headings).toEqual(["Comes from", "Questions", "Decisions", "Specifications"])
    const outline = within(page).getByRole("navigation", { name: "Outline" })
    expect(within(outline).getAllByRole("button").map((entry) => entry.textContent)).toEqual(headings)
    expect(within(page).getAllByRole("button", { name: "Root idea" })).toHaveLength(1)
    expect(within(page).getAllByText("Which store?")).toHaveLength(1)
    expect(within(page).getAllByText("→ One store")).toHaveLength(1)
    expect(within(page).getAllByText("Use typed fields")).toHaveLength(1)

    fireEvent.click(within(outline).getByRole("button", { name: "Decisions" }))
    expect(scrolledCards).toEqual([within(page).getByRole("heading", { name: "Decisions" })])

    fireEvent.click(within(page).getByRole("button", { name: "Root idea" }))
    expect(within(documentPage("Root idea")).getByRole("heading", { level: 2, name: "Root idea" })).toBeInTheDocument()
  })

  it("opens a specification line as its plan's document with that specification's tab selected", async () => {
    await renderBrainstorm()
    fireEvent.click(within(card("overview")).getByRole("link", { name: "flat overview" }))

    const page = documentPage("overview")
    const tabs = within(page).getByRole("tablist", { name: "Document tabs" })
    expect(within(tabs).getByRole("tab", { name: "feat(pi): flat overview" })).toHaveAttribute("aria-selected", "true")
    expect(within(tabs).getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "false")
    const headings = within(page).getAllByRole("heading", { level: 3 }).map((heading) => heading.textContent)
    expect(headings).toEqual(["Today", "What must hold", "Limits"])
    expect(within(page).getByText("Must")).toBeInTheDocument()
  })

  it("marks a done specification's tab", async () => {
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed"))
    fireEvent.click(within(card("lean-3")).getByRole("button", { name: "Expand lean-3" }))
    fireEvent.click(within(card("lean-3")).getByRole("link", { name: "Typed store" }))

    expect(within(documentPage("lean-3")).getByRole("tab", { name: "Typed store, done" })).toHaveAttribute("aria-selected", "true")
  })

  it("goes back to the list with its open sections and scroll position", async () => {
    await renderBrainstorm()
    fireEvent.click(sectionToggle("Landed"))
    const scroller = section("Landed").closest(".overflow-y-auto") as HTMLElement
    scroller.scrollTop = 120

    fireEvent.click(within(card("overview")).getByRole("button", { name: "overview" }))
    expect(documentPage("overview")).toBeInTheDocument()
    expect(scroller.scrollTop).toBe(0)

    fireEvent.click(screen.getByRole("button", { name: "Back to the list" }))
    expect(screen.queryByRole("article")).toBeNull()
    expect(sectionToggle("Landed")).toHaveAttribute("aria-expanded", "true")
    expect(scroller.scrollTop).toBe(120)
    expect(localStorage.getItem(`brainstorm-document:${REF.store}`)).toBeNull()
  })

  it("keeps the open document and tab across a re-read and a remount, stored per brainstorm store", async () => {
    await renderBrainstorm()
    fireEvent.click(within(card("overview")).getByRole("button", { name: "overview" }))
    fireEvent.click(screen.getByRole("tab", { name: "feat(pi): flat overview" }))
    const panel = screen.getByRole("tabpanel")

    const readCount = () => api.callFactory.mock.calls.filter(([action]) => action === "brainstorm.get").length
    const readsBefore = readCount()
    fireEvent.click(screen.getByRole("button", { name: "Approve" }))
    await waitFor(() => expect(readCount()).toBeGreaterThan(readsBefore))
    expect(screen.getByRole("tabpanel")).toBe(panel)
    expect(screen.getByRole("tab", { name: "feat(pi): flat overview" })).toHaveAttribute("aria-selected", "true")

    cleanup()
    render(<ScrolledBrainstorm brainstormRef={REF} origin="session-1" />)
    expect(await screen.findByRole("tab", { name: "feat(pi): flat overview", selected: true })).toBeInTheDocument()

    cleanup()
    await renderBrainstorm({ ...REF, store: "repo/other" })
    expect(screen.queryByRole("article")).toBeNull()
  })

  it("falls back to the list when the stored document's record is gone", async () => {
    localStorage.setItem(`brainstorm-document:${REF.store}`, JSON.stringify({ documentId: "gone", tab: "overview" }))
    await renderBrainstorm()

    expect(screen.queryByRole("article")).toBeNull()
    expect(localStorage.getItem(`brainstorm-document:${REF.store}`)).toBeNull()
  })

  it("opens a specification's plan in its architect's window from its tree row", async () => {
    const openAgentWindow = vi.fn()
    render(<AgentWindowContext.Provider value={openAgentWindow}><ScrolledBrainstorm brainstormRef={REF} origin="session-1" /></AgentWindowContext.Provider>)
    fireEvent.click(within(await screen.findByRole("group", { name: "building-plan" })).getByRole("button", { name: /architect/ }))

    expect(openAgentWindow).toHaveBeenCalledWith("architect:repo/building-plan")
  })

  it("renders an unknown node kind and a dangling link without error", async () => {
    await renderBrainstorm()
    expect(screen.queryByText("From a newer factory")).toBeNull()
    expect(within(card("building-plan")).getByText("Build it")).toBeInTheDocument()
    fireEvent.click(within(card("building-plan")).getByRole("link", { name: "Build it" }))
    expect(within(documentPage("building-plan")).getByText("m1/w1: Build")).toBeInTheDocument()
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
    fireEvent.click(within(overview).getByRole("link", { name: "flat overview" }))
    expect(within(documentPage("overview")).getByRole("button", { name: "Edit Limits" })).toBeInTheDocument()
  })

  it("says it is loading, then why the brainstorm could not be read, instead of showing an empty tab", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {})
    let failRead: (cause: Error) => void = () => {}
    api.callFactory.mockImplementation((action: string) => action === "tasks.list"
      ? Promise.resolve({ tasks: [] })
      : new Promise((_, reject) => { failRead = reject }))
    render(<ScrolledBrainstorm brainstormRef={REF} origin="session-1" />)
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

/** Stands in for the side-question tab of `features/pi`: another pinned tab of the panel. */
function SideQuestionTab({ onClose }: { onClose: () => void }) {
  return <PinnedPanel id="btw" label="btw" icon={MessageCircleQuestion} order={1} onClose={onClose} revealKey="btw-1">why?</PinnedPanel>
}

describe("FactorySidebar in the file panel", () => {
  it("shares one panel with btw and an open file: tabs in order, the file named relative to the working directory", async () => {
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
    const tab = { tab: { id: "tab-1" } } as TabContextValue
    const closeSideQuestion = vi.fn()
    render(
      <TabContext.Provider value={tab}>
        <FilePanelProvider>
          <WorkingDirectory directory="/git/repo" />
          <FactorySidebar factory={{ brainstorm: REF, waves: [] }} origin="session-1" />
          <SideQuestionTab onClose={closeSideQuestion} />
          <OpenFileButton path="/git/repo/docs/plot.png" />
          <FilePanelSlot />
        </FilePanelProvider>
      </TabContext.Provider>,
    )
    const tabNames = () => within(screen.getByRole("tablist", { name: "Panel tabs" })).getAllByRole("tab").map((tabButton) => tabButton.textContent)
    expect(tabNames()).toEqual(["Factory", "btw"])
    expect(screen.getByRole("tab", { name: "btw" })).toHaveAttribute("aria-selected", "true")

    fireEvent.click(screen.getByRole("button", { name: "open file" }))
    expect(await screen.findByRole("tab", { name: "docs/plot.png" })).toBeInTheDocument()
    expect(screen.getAllByRole("complementary", { name: "File panel" })).toHaveLength(1)
    expect(tabNames()).toEqual(["Factory", "btw", "docs/plot.png"])
    expect(screen.getByRole("tab", { name: "docs/plot.png" })).toHaveAttribute("aria-selected", "true")

    fireEvent.click(screen.getByRole("tab", { name: "Factory" }))
    expect(screen.getByRole("tab", { name: "Factory" })).toHaveAttribute("aria-selected", "true")
    fireEvent.click(screen.getByRole("button", { name: "Global" }))
    const ideaCard = within(await screen.findByRole("group", { name: "Map idea" }))
    fireEvent.click(ideaCard.getByRole("button", { name: "Park" }))
    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith(
      "brainstorm.call", expect.objectContaining({ record: "idea", op: "edit", data: { parked: "yes" } }), { origin: "session-1" },
    ))

    fireEvent.click(screen.getByRole("button", { name: "Close btw" }))
    expect(closeSideQuestion).toHaveBeenCalled()
  })
})

describe("FactorySidebar reads", () => {
  const PLAN_READS = ["brainstorm.get", "tasks.list"]
  const PANEL_READS = [...PLAN_READS, "release.status"]
  const [RUNNING_TASK] = CAPTURED_TASKS_LIST.tasks
  const showOtherPanelTab = () => fireEvent.click(screen.getByRole("tab", { name: "btw" }))
  const showFactoryTab = () => fireEvent.click(screen.getByRole("tab", { name: "Factory" }))
  const collapsePanel = () => fireEvent.click(screen.getByRole("button", { name: "Close file panel" }))
  const expandPanel = () => fireEvent.click(screen.getByRole("button", { name: "Open file panel" }))
  const showAnalytics = () => fireEvent.click(screen.getByRole("tab", { name: "Analytics" }))
  const showPlans = () => fireEvent.click(screen.getByRole("tab", { name: "Plans" }))

  it.each([
    ["another panel tab shows", PANEL_READS, showOtherPanelTab, showFactoryTab],
    ["the panel is collapsed", PANEL_READS, collapsePanel, expandPanel],
    ["another factory view shows", PLAN_READS, showAnalytics, showPlans],
  ])("rest while %s; shown again, the last cards stay until the current ones arrive", async (_name, restingReads, hide, show) => {
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "brainstorm.get") return BRAINSTORM
      if (action === "tasks.list") return { tasks: [RUNNING_TASK] }
      if (action === "release.status") return CAPTURED_RELEASE_STATUS
      throw new api.ApiError("unknown", 404, "not_found")
    })
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
    render(
      <TabContext.Provider value={{ tab: { id: "tab-1" } } as TabContextValue}>
        <FilePanelProvider>
          <FactorySidebar factory={{ brainstorm: REF, waves: [] }} />
          <SideQuestionTab onClose={vi.fn()} />
          <FilePanelToggle />
          <FilePanelSlot />
        </FilePanelProvider>
      </TabContext.Provider>,
    )
    const readCounts = () => [
      ...restingReads.map((read) => api.callFactory.mock.calls.filter(([action]) => action === read).length),
      api.listDecided.mock.calls.length,
      api.listOpenAsks.mock.calls.length,
    ]
    showFactoryTab()
    await screen.findByRole("group", { name: "Map idea" })
    await screen.findByRole("group", { name: RUNNING_TASK.title })

    hide()
    const readsBefore = readCounts()
    await act(async () => notices.listeners.forEach((listener) => { void listener() }))
    expect(readCounts()).toEqual(readsBefore)

    show()
    expect(screen.getByRole("group", { name: "Map idea" })).toBeInTheDocument()
    expect(screen.getByRole("group", { name: RUNNING_TASK.title })).toBeInTheDocument()
    await waitFor(() => expect(readCounts()).toEqual(readsBefore.map((count) => count + 1)))
  })
})

describe("FactorySidebar tabs", () => {
  const renderPanel = () => render(
    <TabContext.Provider value={{ tab: { id: "tab-1" } } as TabContextValue}>
      <FilePanelProvider>
        <FactorySidebar factory={{ brainstorm: REF, waves: [] }} />
        <FilePanelSlot />
      </FilePanelProvider>
    </TabContext.Provider>,
  )
  const factoryTabs = () => screen.getByRole("tablist", { name: "Factory views" })
  const factoryTab = (name: string) => within(factoryTabs()).getByRole("tab", { name })
  const scroller = () => screen.getByRole("tabpanel", { name: "Plans" }).closest(".overflow-y-auto") as HTMLElement

  beforeEach(() => vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} }))

  it("shows Plans, Analytics and Docs, no Tree tab, Analytics also without waves of its own", async () => {
    renderPanel()
    expect(within(factoryTabs()).getAllByRole("tab").map((tab) => tab.textContent)).toEqual(["Plans", "Analytics", "Docs"])
    expect(factoryTab("Plans")).toHaveAttribute("aria-selected", "true")
    expect(await screen.findByRole("group", { name: "Map idea" })).toBeInTheDocument()

    fireEvent.click(factoryTab("Analytics"))
    expect(screen.getByRole("tabpanel", { name: "Analytics" })).toHaveTextContent("All waves")
  })

  it("opens Plans when the tab stored before settings moved to the server is the removed Tree", async () => {
    localStorage.setItem("factory-panel-tab", "tree")
    renderPanel()
    expect(factoryTab("Plans")).toHaveAttribute("aria-selected", "true")
    expect(await screen.findByRole("group", { name: "Map idea" })).toBeInTheDocument()
  })

  it("opens the last open tab after a remount", () => {
    renderPanel()
    fireEvent.click(factoryTab("Analytics"))
    cleanup()

    renderPanel()
    expect(factoryTab("Analytics")).toHaveAttribute("aria-selected", "true")
  })

  it("keeps the stored open tab's content when switching away from it first", () => {
    renderPanel()
    fireEvent.click(factoryTab("Analytics"))
    cleanup()
    renderPanel()
    const content = screen.getByRole("tabpanel", { name: "Analytics" }).firstElementChild
    expect(content).not.toBeNull()

    fireEvent.click(factoryTab("Plans"))
    fireEvent.click(factoryTab("Analytics"))
    expect(screen.getByRole("tabpanel", { name: "Analytics" }).firstElementChild).toBe(content)
  })

  it("restores each tab's scroll position when switching away and back", async () => {
    renderPanel()
    await screen.findByRole("group", { name: "Map idea" })
    const scrollingArea = scroller()
    scrollingArea.scrollTop = 120

    fireEvent.click(factoryTab("Analytics"))
    expect(scrollingArea.scrollTop).toBe(0)
    scrollingArea.scrollTop = 40

    fireEvent.click(factoryTab("Plans"))
    expect(scrollingArea.scrollTop).toBe(120)
    fireEvent.click(factoryTab("Analytics"))
    expect(scrollingArea.scrollTop).toBe(40)
  })
})
